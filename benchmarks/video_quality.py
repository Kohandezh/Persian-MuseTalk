"""
Persian-MuseTalk Benchmarks — Visual Quality (KPI-04 FID, KPI-05 SSIM)

SSIM (KPI-05) needs a pixel-aligned reference, so it is measured in the
reconstruction setting: the model re-generates a held-out test video from
that video's own audio, and every generated frame is compared with the
original frame at the same index. Settings follow Wang et al. (2004):
Gaussian window, sigma 1.5, population covariance, RGB, data range 255.

FID (KPI-04) compares the distribution of generated frames with real
frames using ``pytorch-fid`` (Inception-v3 pool3, 2048-d). FID is biased
for small samples; with fewer than 2048 frames per side the covariance is
rank-deficient and the value is not comparable across studies, so the
report flags it.

Usage::

    python -m benchmarks.video_quality probe  --video out.mp4
    python -m benchmarks.video_quality ssim   --gen out.mp4 --ref ref.mp4
    python -m benchmarks.video_quality fid    --gen out1.mp4 out2.mp4 \\
                                              --ref ref1.mp4 ref2.mp4
"""

import argparse
import json
import os
import statistics
import tempfile
from dataclasses import asdict, dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from benchmarks.targets import KPI_TARGETS

FID_MIN_RECOMMENDED_SAMPLES = 2048

Crop = Tuple[int, int, int, int]  # x, y, width, height


@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_s: float


@dataclass
class SsimReport:
    frames_compared: int
    frames_generated: int
    frames_reference: int
    mean: Optional[float]
    std: Optional[float]
    min: Optional[float]
    crop: Optional[Crop]
    resized_generated: bool
    kpi_pass: Optional[bool]


@dataclass
class FidReport:
    fid: float
    generated_frames: int
    reference_frames: int
    sample_size_warning: bool
    kpi_pass: Optional[bool]


def probe_video(path: str) -> VideoInfo:
    """Read FPS, frame count and resolution of a video file."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    duration = count / fps if fps > 0 else 0.0
    return VideoInfo(path, fps, count, width, height, duration)


def read_frames(path: str, crop: Optional[Crop] = None,
                max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
    """Yield RGB uint8 frames, optionally cropped to ``(x, y, w, h)``."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    try:
        n = 0
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if crop is not None:
                x, y, w, h = crop
                frame = frame[y:y + h, x:x + w]
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            n += 1
    finally:
        cap.release()


def ssim_frame(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM of two equally sized RGB uint8 frames (Wang et al. 2004)."""
    from skimage.metrics import structural_similarity  # noqa: WPS433

    return float(structural_similarity(
        a, b, channel_axis=2, data_range=255,
        gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
    ))


def ssim_videos(generated: str, reference: str, crop: Optional[Crop] = None,
                max_frames: Optional[int] = None) -> SsimReport:
    """Mean per-frame SSIM between a generated video and its reference.

    Frames are paired by index. If the generated frames have a different
    size from the reference they are resized to the reference size and
    the report records it.
    """
    scores: List[float] = []
    resized = False
    gen_iter = read_frames(generated, crop, max_frames)
    ref_iter = read_frames(reference, crop, max_frames)
    for gen, ref in zip(gen_iter, ref_iter):
        if gen.shape != ref.shape:
            gen = cv2.resize(gen, (ref.shape[1], ref.shape[0]),
                             interpolation=cv2.INTER_AREA)
            resized = True
        scores.append(ssim_frame(gen, ref))
    gen_info, ref_info = probe_video(generated), probe_video(reference)
    mean = statistics.fmean(scores) if scores else None
    return SsimReport(
        frames_compared=len(scores),
        frames_generated=gen_info.frame_count,
        frames_reference=ref_info.frame_count,
        mean=mean,
        std=statistics.stdev(scores) if len(scores) > 1 else None,
        min=min(scores) if scores else None,
        crop=crop,
        resized_generated=resized,
        kpi_pass=KPI_TARGETS["KPI-05"].passes(mean),
    )


def _dump_frames(videos: Sequence[str], out_dir: str, crop: Optional[Crop],
                 max_frames: Optional[int]) -> int:
    n = 0
    for vid_idx, video in enumerate(videos):
        for frame_idx, frame in enumerate(read_frames(video, crop, max_frames)):
            name = os.path.join(out_dir, f"{vid_idx:04d}_{frame_idx:06d}.png")
            cv2.imwrite(name, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            n += 1
    return n


def fid_videos(generated: Sequence[str], reference: Sequence[str],
               crop: Optional[Crop] = None, max_frames: Optional[int] = None,
               device: str = "cpu", batch_size: int = 32) -> FidReport:
    """FID between all frames of the generated and reference videos."""
    from pytorch_fid.fid_score import calculate_fid_given_paths  # noqa: WPS433

    with tempfile.TemporaryDirectory(prefix="persian-musetalk_fid_") as tmp:
        gen_dir, ref_dir = os.path.join(tmp, "gen"), os.path.join(tmp, "ref")
        os.makedirs(gen_dir)
        os.makedirs(ref_dir)
        n_gen = _dump_frames(generated, gen_dir, crop, max_frames)
        n_ref = _dump_frames(reference, ref_dir, crop, max_frames)
        if min(n_gen, n_ref) < 2:
            raise ValueError("FID needs at least 2 frames per side")
        fid = float(calculate_fid_given_paths(
            [gen_dir, ref_dir], batch_size=batch_size, device=device,
            dims=2048, num_workers=0,
        ))
    return FidReport(
        fid=fid,
        generated_frames=n_gen,
        reference_frames=n_ref,
        sample_size_warning=min(n_gen, n_ref) < FID_MIN_RECOMMENDED_SAMPLES,
        kpi_pass=KPI_TARGETS["KPI-04"].passes(fid),
    )


def _parse_crop(text: Optional[str]) -> Optional[Crop]:
    if not text:
        return None
    x, y, w, h = (int(v) for v in text.split(","))
    return x, y, w, h


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Visual quality KPIs")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe")
    p_probe.add_argument("--video", required=True)

    p_ssim = sub.add_parser("ssim")
    p_ssim.add_argument("--gen", required=True)
    p_ssim.add_argument("--ref", required=True)
    p_ssim.add_argument("--crop", help="x,y,w,h applied to both videos")
    p_ssim.add_argument("--max-frames", type=int)

    p_fid = sub.add_parser("fid")
    p_fid.add_argument("--gen", nargs="+", required=True)
    p_fid.add_argument("--ref", nargs="+", required=True)
    p_fid.add_argument("--crop")
    p_fid.add_argument("--max-frames", type=int)
    p_fid.add_argument("--device", default="cpu")

    args = parser.parse_args(argv)
    if args.cmd == "probe":
        result = asdict(probe_video(args.video))
    elif args.cmd == "ssim":
        result = asdict(ssim_videos(args.gen, args.ref, _parse_crop(args.crop),
                                    args.max_frames))
    else:
        result = asdict(fid_videos(args.gen, args.ref, _parse_crop(args.crop),
                                   args.max_frames, device=args.device))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
