#!/usr/bin/env python3
"""
Per-clip quality gates for the Persian audio-visual dataset.

Run on the 25 fps clips produced by the MuseTalk conversion/segmentation
step (``ffmpeg -r 25 -crf 15``, segments of <= 30 s). For each clip:

* **format** (ffprobe): frame rate ~25 and constant, short side, duration,
  audio stream present with sample rate / channel limits;
* **audio** (decoded to 16 kHz mono, as MuseTalk uses it): SNR estimate,
  silence ratio, clipping ratio;
* **face** (OpenCV Haar frontal-face cascade on N sampled frames): share of
  frames with exactly one face, median face height, share of frames with a
  frontal detection (a crude yaw proxy);
* **sync** (optional): SyncNet AV offset / confidence through
  ``benchmarks.lip_sync`` -- only when ``--syncnet-dir`` is given;
  otherwise the gate is reported as ``skipped``.

Default thresholds (all overridable on the command line):

==========================  ========  ======================================
option                      default   why
==========================  ========  ======================================
--fps / --fps-tol           25 / 0.1  MuseTalk trains on 25 fps; avg and
                                      nominal rate must both match (CFR)
--min-short-side            1080      recording protocol: >= 1080p camera
--min-duration              6.4 s     MuseTalk's loader skips clips with
                                      < T*10 = 160 frames (n_sample_frames 16)
--max-duration              30.5 s    30 s segments + muxer slack
--min-audio-sr              16000     MuseTalk resamples to 16 kHz mono
--max-audio-channels        2
--min-snr                   30 dB     protocol target (estimate is crude)
--max-silence               0.5       mostly-silent clips teach little
--max-clipping              0.001     share of samples at full scale
--sample-frames             16        frames passed to the face detector
--min-single-face           0.9       share of frames with exactly one face
--min-face-height           200 px    MuseTalk stage-2 ``min_face_size``
--min-frontal               0.9       share of frames with a frontal face
--max-av-offset             1 frame   SyncNet offset (only with SyncNet)
--min-sync-conf             3.0       SyncNet LSE-C (lenient; calibrate)
==========================  ========  ======================================

The metric functions (``frame_energies_db``, ``estimate_snr_db``,
``silence_ratio``, ``clipping_ratio``, ``single_face_ratio``,
``median_face_height``, ``frontal_ratio``, ``parse_ffprobe``,
``evaluate_gates``) are pure and unit-tested.

Usage::

    python datasets/persian/qc.py --clips /data/clips/*.mp4 \\
        --out-csv qc.csv --summary-json qc_summary.json [--syncnet-dir /opt/syncnet_python]

Exit code 0 when the run completed (inspect the CSV for per-clip results),
2 on usage errors. ``--fail-on-reject`` makes rejected clips exit 1.
"""

import argparse
import csv
import glob
import json
import math
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_SR = 16000
DB_FLOOR = -120.0

Box = Tuple[int, int, int, int]  # x, y, w, h


@dataclass
class Thresholds:
    fps: float = 25.0
    fps_tol: float = 0.1
    min_short_side: int = 1080
    min_duration: float = 6.4
    max_duration: float = 30.5
    min_audio_sr: int = 16000
    max_audio_channels: int = 2
    min_snr: float = 30.0
    max_silence: float = 0.5
    max_clipping: float = 0.001
    min_single_face: float = 0.9
    min_face_height: float = 200.0
    min_frontal: float = 0.9
    max_av_offset: int = 1
    min_sync_conf: float = 3.0


# ------------------------------------------------------------------ format

@dataclass
class ProbeInfo:
    duration: Optional[float]
    width: Optional[int]
    height: Optional[int]
    fps_avg: Optional[float]
    fps_nominal: Optional[float]
    video_codec: Optional[str]
    nb_frames: Optional[int]
    audio_sr: Optional[int]
    audio_channels: Optional[int]


def _rate(text: Optional[str]) -> Optional[float]:
    if not text or "/" not in text:
        try:
            return float(text) if text else None
        except ValueError:
            return None
    num, den = text.split("/", 1)
    try:
        num_f, den_f = float(num), float(den)
    except ValueError:
        return None
    return num_f / den_f if den_f else None


def parse_ffprobe(info: dict) -> ProbeInfo:
    """Reduce ``ffprobe -show_streams -show_format`` JSON to what QC needs."""
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
    duration = info.get("format", {}).get("duration") or video.get("duration")
    nb = video.get("nb_frames")
    return ProbeInfo(
        duration=float(duration) if duration else None,
        width=video.get("width"), height=video.get("height"),
        fps_avg=_rate(video.get("avg_frame_rate")),
        fps_nominal=_rate(video.get("r_frame_rate")),
        video_codec=video.get("codec_name"),
        nb_frames=int(nb) if nb and str(nb).isdigit() else None,
        audio_sr=int(audio["sample_rate"]) if audio.get("sample_rate") else None,
        audio_channels=audio.get("channels"),
    )


def ffprobe(path: str) -> ProbeInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_streams", "-show_format", path],
        check=True, capture_output=True, text=True).stdout
    return parse_ffprobe(json.loads(out))


# ------------------------------------------------------------------- audio

def decode_audio(path: str, sr: int = ANALYSIS_SR) -> np.ndarray:
    """Decode the first audio stream to mono float32 in [-1, 1]."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "1",
         "-ar", str(sr), "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def frame_energies_db(x: np.ndarray, sr: int, frame_ms: float = 25.0,
                      hop_ms: float = 10.0) -> np.ndarray:
    """RMS level of each analysis frame in dBFS (floored at -120 dB)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    frame = max(1, int(round(sr * frame_ms / 1000)))
    hop = max(1, int(round(sr * hop_ms / 1000)))
    if x.size < frame:
        x = np.pad(x, (0, frame - x.size))
    n = 1 + (x.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1))
    return np.maximum(20 * np.log10(np.maximum(rms, 1e-12)), DB_FLOOR)


def estimate_snr_db(energies_db: np.ndarray, noise_pct: float = 10.0,
                    speech_pct: float = 90.0) -> float:
    """Crude SNR: loud-frame level minus noise-floor level (percentiles).

    Assumes the clip contains both speech and pauses; it over-estimates
    the SNR of speech with no pauses and is not a substitute for a
    measured noise floor (record 5 s of room tone per session).
    """
    e = np.asarray(energies_db, dtype=np.float64)
    if e.size == 0:
        return float("nan")
    return float(np.percentile(e, speech_pct) - np.percentile(e, noise_pct))


def silence_ratio(energies_db: np.ndarray, noise_pct: float = 10.0,
                  speech_pct: float = 90.0, margin_db: float = 6.0,
                  max_below_speech_db: float = 40.0) -> float:
    """Share of frames quieter than ``max(noise + margin, speech - 40 dB)``."""
    e = np.asarray(energies_db, dtype=np.float64)
    if e.size == 0:
        return float("nan")
    noise = np.percentile(e, noise_pct)
    speech = np.percentile(e, speech_pct)
    threshold = max(noise + margin_db, speech - max_below_speech_db)
    return float(np.mean(e < threshold))


def clipping_ratio(x: np.ndarray, level: float = 0.999) -> float:
    x = np.asarray(x)
    return float(np.mean(np.abs(x) >= level)) if x.size else float("nan")


# -------------------------------------------------------------------- face

def load_cascade(name: str = "haarcascade_frontalface_default.xml"):
    """Return the bundled OpenCV Haar cascade, or ``None`` if unavailable."""
    try:
        import cv2
    except ImportError:
        return None
    base = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if not base or not Path(base, name).is_file():
        return None
    cascade = cv2.CascadeClassifier(str(Path(base, name)))
    return None if cascade.empty() else cascade


def sample_frames(path: str, n: int) -> List[np.ndarray]:
    """Return up to ``n`` BGR frames spread uniformly over the clip."""
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        frames = []
        ok, frame = cap.read()
        while ok:
            frames.append(frame)
            ok, frame = cap.read()
        cap.release()
        if not frames:
            return []
        keep = np.unique(np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int))
        return [frames[i] for i in keep]
    wanted = set(np.unique(np.linspace(0, total - 1, min(n, total)).astype(int)).tolist())
    frames = []
    for i in range(total):
        if not cap.grab():
            break
        if i in wanted:
            ok, frame = cap.retrieve()
            if ok:
                frames.append(frame)
        if len(frames) == len(wanted):
            break
    cap.release()
    return frames


def detect_faces(frames: Sequence[np.ndarray], cascade, detect_height: int = 540,
                 min_face_px: int = 80) -> List[List[Box]]:
    """Frontal-face boxes per frame, in original pixel coordinates.

    Frames taller than ``detect_height`` are downscaled for speed; boxes
    are scaled back. ``min_face_px`` is in original pixels.
    """
    import cv2
    result: List[List[Box]] = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        scale = min(1.0, detect_height / gray.shape[0])
        small = cv2.resize(gray, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA) if scale < 1 else gray
        small = cv2.equalizeHist(small)
        min_px = max(20, int(min_face_px * scale))
        boxes = cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5,
                                         minSize=(min_px, min_px))
        result.append([tuple(int(round(v / scale)) for v in b) for b in
                       (boxes if len(boxes) else [])])
    return result


def single_face_ratio(detections: Sequence[Sequence[Box]]) -> float:
    if not detections:
        return 0.0
    return sum(1 for d in detections if len(d) == 1) / len(detections)


def median_face_height(detections: Sequence[Sequence[Box]]) -> Optional[float]:
    """Median box height over frames with exactly one face (None if none)."""
    heights = [d[0][3] for d in detections if len(d) == 1]
    return float(np.median(heights)) if heights else None


def frontal_ratio(detections: Sequence[Sequence[Box]]) -> float:
    """Share of sampled frames where the frontal cascade fires at all.

    A crude yaw proxy: the frontal cascade stops firing beyond roughly
    +-30 deg of yaw. It does not measure yaw and is not landmark based.
    """
    if not detections:
        return 0.0
    return sum(1 for d in detections if len(d) >= 1) / len(detections)


# -------------------------------------------------------------------- sync

def run_syncnet(clips: Sequence[str], syncnet_dir: str) -> Dict[str, dict]:
    """AV offset / LSE via benchmarks.lip_sync (needs a syncnet_python checkout)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from benchmarks.lip_sync import evaluate_videos  # noqa: WPS433
    summary = evaluate_videos(list(clips), syncnet_dir)
    out = {}
    for item in summary.per_video:
        p = item.primary
        out[item.video] = {
            "sync_av_offset": p.av_offset if p else None,
            "sync_lse_d": p.lse_d if p else None,
            "sync_lse_c": p.lse_c if p else None,
            "sync_error": item.error,
        }
    return out


# ------------------------------------------------------------------- gates

GATES = ("fps", "resolution", "duration", "audio_format", "snr", "silence",
         "clipping", "single_face", "face_height", "frontal", "sync")


def _finite(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def evaluate_gates(m: dict, th: Thresholds) -> Tuple[Dict[str, Optional[bool]], List[str]]:
    """Apply thresholds to a metrics dict. A gate is ``None`` when skipped."""
    g: Dict[str, Optional[bool]] = {}
    reasons: List[str] = []

    def check(name: str, ok: bool, why: str) -> None:
        g[name] = bool(ok)
        if not ok:
            reasons.append(f"{name}: {why}")

    fa, fn = m.get("fps_avg"), m.get("fps_nominal")
    check("fps", _finite(fa) and _finite(fn) and abs(fa - th.fps) <= th.fps_tol
          and abs(fn - th.fps) <= th.fps_tol,
          f"avg={fa} nominal={fn}, need {th.fps}+-{th.fps_tol} (constant)")
    w, h = m.get("width"), m.get("height")
    check("resolution", bool(w and h) and min(w, h) >= th.min_short_side,
          f"{w}x{h}, short side < {th.min_short_side}")
    d = m.get("duration_s")
    check("duration", _finite(d) and th.min_duration <= d <= th.max_duration,
          f"{d} s outside [{th.min_duration}, {th.max_duration}]")
    sr, ch = m.get("audio_sr"), m.get("audio_channels")
    check("audio_format", bool(sr) and sr >= th.min_audio_sr and bool(ch)
          and ch <= th.max_audio_channels,
          f"sr={sr} channels={ch}")
    snr = m.get("snr_db")
    check("snr", _finite(snr) and snr >= th.min_snr, f"{snr} dB < {th.min_snr}")
    sil = m.get("silence_ratio")
    check("silence", _finite(sil) and sil <= th.max_silence, f"{sil} > {th.max_silence}")
    clip = m.get("clipping_ratio")
    check("clipping", _finite(clip) and clip <= th.max_clipping,
          f"{clip} > {th.max_clipping}")
    if m.get("face_checked", True):
        sf = m.get("single_face_ratio")
        check("single_face", _finite(sf) and sf >= th.min_single_face,
              f"{sf} < {th.min_single_face}")
        fh = m.get("median_face_height_px")
        check("face_height", _finite(fh) and fh >= th.min_face_height,
              f"{fh} px < {th.min_face_height}")
        fr = m.get("frontal_ratio")
        check("frontal", _finite(fr) and fr >= th.min_frontal, f"{fr} < {th.min_frontal}")
    else:
        g["single_face"] = g["face_height"] = g["frontal"] = None
    if m.get("sync_checked"):
        off, conf = m.get("sync_av_offset"), m.get("sync_lse_c")
        check("sync", _finite(off) and abs(off) <= th.max_av_offset and _finite(conf)
              and conf >= th.min_sync_conf,
              f"offset={off} conf={conf} ({m.get('sync_error') or 'ok'})")
    else:
        g["sync"] = None
    return g, reasons


# --------------------------------------------------------------------- run

def measure_clip(path: str, cascade, n_frames: int) -> dict:
    m: dict = {"clip": path}
    try:
        p = ffprobe(path)
        m.update(duration_s=p.duration, width=p.width, height=p.height,
                 fps_avg=p.fps_avg, fps_nominal=p.fps_nominal,
                 video_codec=p.video_codec, audio_sr=p.audio_sr,
                 audio_channels=p.audio_channels)
    except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        m["error"] = f"ffprobe: {exc}"
        return m
    if p.audio_sr:
        try:
            x = decode_audio(path)
            e = frame_energies_db(x, ANALYSIS_SR)
            m.update(snr_db=round(estimate_snr_db(e), 2),
                     silence_ratio=round(silence_ratio(e), 4),
                     clipping_ratio=round(clipping_ratio(x), 6))
        except subprocess.CalledProcessError as exc:
            m["error"] = f"audio decode: {exc}"
    if cascade is None:
        m["face_checked"] = False
    else:
        dets = detect_faces(sample_frames(path, n_frames), cascade)
        mh = median_face_height(dets)
        m.update(face_checked=True, frames_sampled=len(dets),
                 single_face_ratio=round(single_face_ratio(dets), 4),
                 median_face_height_px=mh,
                 frontal_ratio=round(frontal_ratio(dets), 4))
    return m


CSV_COLUMNS = ("clip", "duration_s", "width", "height", "fps_avg", "fps_nominal",
               "video_codec", "audio_sr", "audio_channels", "snr_db",
               "silence_ratio", "clipping_ratio", "frames_sampled",
               "single_face_ratio", "median_face_height_px", "frontal_ratio",
               "sync_av_offset", "sync_lse_d", "sync_lse_c") + \
              tuple(f"gate_{g}" for g in GATES) + ("passed", "reasons", "error")


def _fmt_gate(v: Optional[bool]) -> str:
    return "skipped" if v is None else ("pass" if v else "fail")


def run_qc(clips: Sequence[str], th: Thresholds, n_frames: int = 16,
           syncnet_dir: Optional[str] = None, cascade="auto") -> Tuple[List[dict], dict]:
    if cascade == "auto":
        cascade = load_cascade()
    rows = [measure_clip(c, cascade, n_frames) for c in clips]
    if syncnet_dir:
        sync = run_syncnet(clips, syncnet_dir)
        for r in rows:
            r.update(sync.get(r["clip"], {}), sync_checked=True)
    hours_total = hours_pass = 0.0
    fail_counts = {g: 0 for g in GATES}
    for r in rows:
        gates, reasons = evaluate_gates(r, th)
        if r.get("error"):
            reasons.insert(0, r["error"])
        for g in GATES:
            r[f"gate_{g}"] = _fmt_gate(gates.get(g))
            if gates.get(g) is False:
                fail_counts[g] += 1
        r["passed"] = not r.get("error") and all(v is not False for v in gates.values())
        r["reasons"] = "; ".join(reasons)
        dur = r.get("duration_s") or 0.0
        hours_total += dur / 3600
        if r["passed"]:
            hours_pass += dur / 3600
    summary = {
        "clips": len(rows),
        "passed": sum(1 for r in rows if r["passed"]),
        "hours_total": round(hours_total, 4),
        "hours_passed": round(hours_pass, 4),
        "failures_per_gate": fail_counts,
        "face_gate": "run" if cascade is not None else "skipped (no Haar cascade)",
        "sync_gate": "run" if syncnet_dir else "skipped (no --syncnet-dir)",
        "thresholds": asdict(th),
        "sample_frames": n_frames,
    }
    return rows, summary


def write_csv(rows: Sequence[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in CSV_COLUMNS})


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Per-clip QC gates (see module docstring).")
    ap.add_argument("--clips", nargs="+", required=True,
                    help="clip files or glob patterns")
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path)
    ap.add_argument("--sample-frames", type=int, default=16)
    ap.add_argument("--syncnet-dir", help="joonson/syncnet_python checkout (enables sync gate)")
    ap.add_argument("--fail-on-reject", action="store_true")
    defaults = Thresholds()
    for f in fields(Thresholds):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(getattr(defaults, f.name)),
                        default=getattr(defaults, f.name), dest=f.name)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        print("ERROR: ffmpeg/ffprobe not on PATH", file=sys.stderr)
        return 2
    clips: List[str] = []
    for pattern in args.clips:
        matches = sorted(glob.glob(pattern))
        clips.extend(matches if matches else [pattern])
    missing = [c for c in clips if not Path(c).is_file()]
    if missing:
        print(f"ERROR: not found: {missing[:5]}", file=sys.stderr)
        return 2
    th = Thresholds(**{f.name: getattr(args, f.name) for f in fields(Thresholds)})
    rows, summary = run_qc(clips, th, args.sample_frames, args.syncnet_dir)
    write_csv(rows, args.out_csv)
    if args.summary_json:
        args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("clips", "passed", "hours_total",
                                              "hours_passed", "failures_per_gate",
                                              "face_gate", "sync_gate")}, indent=2))
    return 1 if args.fail_on_reject and summary["passed"] < summary["clips"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
