"""
Tests for the KPI benchmark harness (benchmarks/).

CPU-only and self-contained: synthetic audio/video is generated in a temp
directory; no model weights or network access are needed.
"""

import time
import wave

import numpy as np
import pytest

from benchmarks.latency import (
    DEFAULT_RUNS, check_audio_format, measure_latency, summarise,
)
from benchmarks.lip_sync import lse_from_distances
from benchmarks.targets import KPI_TARGETS


# ---------------------------------------------------------------- targets

def test_target_comparators_and_unmeasured():
    from benchmarks.targets import KpiTarget
    assert KpiTarget("time", "<", 3).passes(2) is True
    assert KpiTarget("time", "<", 3).passes(3) is False
    assert KpiTarget("speed", ">=", 2).passes(2) is True
    assert KPI_TARGETS["KPI-05"].passes(0.9) is None
    assert KPI_TARGETS["KPI-06"].passes(None) is None


# ---------------------------------------------------------------- latency

def test_summarise_statistics():
    report = summarise([100.0, 200.0, 300.0, 400.0], runs_requested=4)
    assert report.mean_ms == pytest.approx(250.0)
    assert report.median_ms == pytest.approx(250.0)
    assert report.min_ms == 100.0 and report.max_ms == 400.0
    assert report.p95_ms == pytest.approx(385.0)
    # Fewer than the default 100 runs: the KPI is not judged.
    assert report.kpi_pass is None


def test_kpi_judged_only_on_full_series(monkeypatch):
    from benchmarks.targets import KpiTarget
    monkeypatch.setitem(KPI_TARGETS, "KPI-01", KpiTarget("ms", "<", 15))
    full = summarise([10.0] * DEFAULT_RUNS, runs_requested=DEFAULT_RUNS)
    assert full.kpi_pass is True
    partial = summarise([10.0] * (DEFAULT_RUNS - 1), runs_requested=DEFAULT_RUNS)
    assert partial.kpi_pass is None


def test_measure_latency_counts_failures():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] % 2 == 0:
            raise RuntimeError("boom")
        time.sleep(0.002)

    report = measure_latency(flaky, runs=10)
    assert report.runs_requested == 10
    assert report.runs_succeeded == 5
    assert report.min_ms >= 2.0


def test_check_audio_format(tmp_path):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(np.zeros(1600, dtype=np.int16).tobytes())
    assert check_audio_format(str(path)) == (16000, 1)
    bad = tmp_path / "b.wav"
    bad.write_bytes(b"not a wav")
    with pytest.raises(ValueError):
        check_audio_format(str(bad))


# ---------------------------------------------------------------- lip sync

def test_lse_from_distances_in_sync():
    vshift = 15
    frames = 50
    dists = np.full((frames, 2 * vshift + 1), 12.0)
    dists[:, vshift] = 6.0  # minimum at zero offset
    result = lse_from_distances(dists, vshift)
    assert result.av_offset == 0
    assert result.lse_d == pytest.approx(6.0)
    assert result.lse_c == pytest.approx(6.0)  # median 12 - min 6
    assert result.frames == frames


def test_lse_from_distances_offset_sign():
    vshift = 15
    dists = np.full((10, 31), 10.0)
    dists[:, 18] = 7.0  # argmin index 18 -> offset 15 - 18 = -3
    assert lse_from_distances(dists, vshift).av_offset == -3


def test_lse_rejects_wrong_shape():
    with pytest.raises(ValueError):
        lse_from_distances(np.zeros((10, 30)), 15)


# ---------------------------------------------------------------- video

def _write_video(path, frames, fps=25):
    cv2 = pytest.importorskip("cv2")
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def test_probe_and_ssim(tmp_path):
    pytest.importorskip("skimage")
    from benchmarks.video_quality import probe_video, ssim_videos

    rng = np.random.default_rng(0)
    base = [rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for _ in range(12)]
    noisy = [np.clip(f.astype(int) + rng.integers(-60, 61, f.shape), 0, 255)
             .astype(np.uint8) for f in base]
    ref, same, other = tmp_path / "ref.avi", tmp_path / "same.avi", tmp_path / "noisy.avi"
    _write_video(ref, base)
    _write_video(same, base)
    _write_video(other, noisy)

    info = probe_video(str(ref))
    assert (info.width, info.height) == (64, 64)
    assert info.fps == pytest.approx(25.0)
    assert info.frame_count == 12

    identical = ssim_videos(str(same), str(ref))
    assert identical.frames_compared == 12
    assert identical.mean == pytest.approx(1.0, abs=1e-6)
    degraded = ssim_videos(str(other), str(ref))
    assert degraded.mean < identical.mean
