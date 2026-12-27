"""
Persian-MuseTalk Benchmarks — Lip-Sync Error (KPI-02 LSE-D, KPI-03 LSE-C)

LSE-D / LSE-C are computed with the pretrained SyncNet of Chung &
Zisserman (2016) through the reference implementation
https://github.com/joonson/syncnet_python (MIT License). That repository
and its weights (``data/syncnet_v2.model``, ``detectors/s3fd/weights/
sfd_face.pth`` — fetched by its ``download_model.sh``) are NOT vendored
here; point ``--syncnet-dir`` at a local checkout.

Definitions (identical to ``SyncNetInstance.evaluate``): for every video
frame SyncNet gives the audio-visual embedding distance at each offset in
``[-vshift, +vshift]``. Averaging over frames gives ``mdist`` (one value
per offset); then

    LSE-D = min(mdist)                       (lower is better)
    LSE-C = median(mdist) - min(mdist)       (higher is better)
    AV offset = vshift - argmin(mdist)       (frames; 0 means in sync)

Usage::

    python -m benchmarks.lip_sync --syncnet-dir /opt/syncnet_python \\
        --videos out1.mp4 out2.mp4 --json lse.json
"""

import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from typing import List, Optional, Sequence

import numpy as np

from benchmarks.targets import KPI_TARGETS

DEFAULT_VSHIFT = 15
DEFAULT_BATCH_SIZE = 20
DEFAULT_MIN_TRACK = 100  # frames; syncnet_python's default (4 s at 25 fps)


@dataclass
class LseResult:
    lse_d: float
    lse_c: float
    av_offset: int
    frames: int


@dataclass
class VideoLse:
    video: str
    tracks: List[LseResult] = field(default_factory=list)
    primary: Optional[LseResult] = None  # longest face track
    error: Optional[str] = None


@dataclass
class LseSummary:
    videos_requested: int
    videos_scored: int
    mean_lse_d: Optional[float]
    mean_lse_c: Optional[float]
    std_lse_d: Optional[float]
    std_lse_c: Optional[float]
    kpi02_pass: Optional[bool]
    kpi03_pass: Optional[bool]
    per_video: List[VideoLse] = field(default_factory=list)


def lse_from_distances(dists: np.ndarray, vshift: int = DEFAULT_VSHIFT) -> LseResult:
    """Compute LSE-D / LSE-C from a ``(frames, 2*vshift+1)`` distance matrix."""
    dists = np.asarray(dists, dtype=np.float64)
    if dists.ndim != 2 or dists.shape[1] != 2 * vshift + 1:
        raise ValueError(f"expected (frames, {2 * vshift + 1}) distances, "
                         f"got {dists.shape}")
    mdist = dists.mean(axis=0)
    min_idx = int(np.argmin(mdist))
    min_val = float(mdist[min_idx])
    return LseResult(
        lse_d=min_val,
        lse_c=float(np.median(mdist) - min_val),
        av_offset=vshift - min_idx,
        frames=int(dists.shape[0]),
    )


def _run_face_pipeline(syncnet_dir: str, video: str, data_dir: str,
                       reference: str, min_track: int) -> List[str]:
    """Run syncnet_python's detection/tracking/cropping; return crop clips."""
    subprocess.run(
        [sys.executable, "run_pipeline.py", "--videofile", os.path.abspath(video),
         "--reference", reference, "--data_dir", data_dir,
         "--min_track", str(min_track), "--overwrite"],
        cwd=syncnet_dir, check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    return sorted(glob.glob(os.path.join(data_dir, "pycrop", reference, "0*.avi")))


def evaluate_videos(videos: Sequence[str], syncnet_dir: str,
                    min_track: int = DEFAULT_MIN_TRACK,
                    vshift: int = DEFAULT_VSHIFT,
                    batch_size: int = DEFAULT_BATCH_SIZE) -> LseSummary:
    """Score each video; the dataset value is the mean over videos."""
    syncnet_dir = os.path.abspath(syncnet_dir)
    sys.path.insert(0, syncnet_dir)
    try:
        from SyncNetInstance import SyncNetInstance  # noqa: WPS433
    finally:
        sys.path.remove(syncnet_dir)

    model = SyncNetInstance()
    model.loadParameters(os.path.join(syncnet_dir, "data", "syncnet_v2.model"))

    per_video: List[VideoLse] = []
    with tempfile.TemporaryDirectory(prefix="persian-musetalk_lse_") as data_dir:
        for idx, video in enumerate(videos):
            reference = f"v{idx:04d}"
            item = VideoLse(video=video)
            try:
                crops = _run_face_pipeline(syncnet_dir, video, data_dir,
                                           reference, min_track)
                if not crops:
                    raise RuntimeError("no face track of sufficient length")
                opt = SimpleNamespace(
                    tmp_dir=os.path.join(data_dir, "pytmp"), reference=reference,
                    batch_size=batch_size, vshift=vshift,
                )
                for crop in crops:
                    _, _, dists = model.evaluate(opt, videofile=crop)
                    item.tracks.append(lse_from_distances(dists, vshift))
                item.primary = max(item.tracks, key=lambda r: r.frames)
            except (subprocess.CalledProcessError, RuntimeError, ValueError) as exc:
                item.error = str(exc)
            per_video.append(item)

    scored = [v.primary for v in per_video if v.primary is not None]
    lse_d = [r.lse_d for r in scored]
    lse_c = [r.lse_c for r in scored]
    mean_d = statistics.fmean(lse_d) if lse_d else None
    mean_c = statistics.fmean(lse_c) if lse_c else None
    return LseSummary(
        videos_requested=len(videos),
        videos_scored=len(scored),
        mean_lse_d=mean_d,
        mean_lse_c=mean_c,
        std_lse_d=statistics.stdev(lse_d) if len(lse_d) > 1 else None,
        std_lse_c=statistics.stdev(lse_c) if len(lse_c) > 1 else None,
        kpi02_pass=KPI_TARGETS["KPI-02"].passes(mean_d),
        kpi03_pass=KPI_TARGETS["KPI-03"].passes(mean_c),
        per_video=per_video,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="LSE-D / LSE-C via SyncNet")
    parser.add_argument("--syncnet-dir", required=True,
                        help="local checkout of joonson/syncnet_python with weights")
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--min-track", type=int, default=DEFAULT_MIN_TRACK)
    parser.add_argument("--json", help="write the summary to this path")
    args = parser.parse_args(argv)

    summary = evaluate_videos(args.videos, args.syncnet_dir, args.min_track)
    text = json.dumps(asdict(summary), indent=2)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text)
    return 0 if summary.videos_scored == summary.videos_requested else 1


if __name__ == "__main__":
    raise SystemExit(main())
