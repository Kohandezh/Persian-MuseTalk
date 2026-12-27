#!/usr/bin/env python3
"""
Exact and near-duplicate detection for dataset clips.

* **Exact**: identical SHA-256 of the file bytes.
* **Video near-duplicate**: average hash (aHash) of ``--frames`` frames
  sampled at the same relative positions in each clip; the distance is the
  mean Hamming distance (bits out of ``hash_size**2``) over those frames.
* **Audio near-duplicate**: log-energy envelope of the 16 kHz mono audio
  (20 ms frames, 10 ms hop = 100 Hz), compared by normalised
  cross-correlation (Pearson over the overlap, lags up to ``--max-lag``
  seconds, overlap of at least ``--min-overlap`` of the shorter clip).

Verdicts for a pair:

``exact``           same SHA-256
``near_duplicate``  video distance <= ``--video-threshold`` **and**
                    audio NCC >= ``--audio-threshold`` (re-encode, rescale,
                    re-upload of the same take)
``audio_only``      audio similar, video not (re-used/dubbed audio: review)
``video_only``      video similar, audio not -- normal for two takes of
                    the same speaker in the same session (same framing and
                    lighting), therefore only reported with
                    ``--report-video-only``

Pairs are compared all-against-all (O(N^2)); audio is only compared when
the shorter/longer duration ratio is >= ``--min-duration-ratio``.

Usage::

    python datasets/persian/dedup.py --clips /data/clips/*.mp4 --out-csv dups.csv
"""

import argparse
import csv
import glob
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ANALYSIS_SR = 16000
ENVELOPE_FLOOR_DB = -80.0


# ------------------------------------------------------------------ exact

def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def exact_duplicate_groups(paths: Sequence[str]) -> List[List[str]]:
    by_hash: Dict[str, List[str]] = defaultdict(list)
    for p in paths:
        by_hash[sha256_file(p)].append(p)
    return [sorted(g) for g in by_hash.values() if len(g) > 1]


# ------------------------------------------------------------------ video

def average_hash(frame: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """aHash: grey, resize to hash_size x hash_size, bit = pixel > mean."""
    import cv2
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32)
    return (small > small.mean()).ravel()


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(np.asarray(a, bool) != np.asarray(b, bool)))


def sample_frames(path: str, n: int) -> List[np.ndarray]:
    """``n`` frames at uniform relative positions (decoded sequentially)."""
    import cv2
    cap = cv2.VideoCapture(path)
    frames = []
    ok, frame = cap.read()
    while ok:
        frames.append(frame)
        ok, frame = cap.read()
    cap.release()
    if not frames:
        return []
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return [frames[i] for i in idx]


def video_signature(path: str, n_frames: int = 8, hash_size: int = 8) -> Optional[np.ndarray]:
    frames = sample_frames(path, n_frames)
    if not frames:
        return None
    return np.stack([average_hash(f, hash_size) for f in frames])


def signature_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean Hamming distance over frames at matching relative positions."""
    n = min(len(a), len(b))
    if n == 0:
        return float("inf")
    return float(np.mean([hamming(a[i], b[i]) for i in range(n)]))


# ------------------------------------------------------------------ audio

def decode_audio(path: str, sr: int = ANALYSIS_SR) -> Optional[np.ndarray]:
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "1",
         "-ar", str(sr), "-f", "f32le", "-"], capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return None
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def audio_envelope(x: np.ndarray, sr: int = ANALYSIS_SR, frame_ms: float = 20.0,
                   hop_ms: float = 10.0) -> np.ndarray:
    """Log-energy envelope (dB, floored at -80 dBFS), one value per hop."""
    x = np.asarray(x, dtype=np.float64).ravel()
    frame = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    if x.size < frame:
        return np.zeros(0)
    n = 1 + (x.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    energy = np.mean(x[idx] ** 2, axis=1)
    return np.maximum(10 * np.log10(np.maximum(energy, 1e-20)), ENVELOPE_FLOOR_DB)


def envelope_ncc(a: np.ndarray, b: np.ndarray, max_lag: int,
                 min_overlap: int) -> Tuple[float, int]:
    """Max Pearson correlation of ``a[l]`` vs ``b[l - lag]`` over the overlap.

    Returns ``(ncc, lag)``; ``(nan, 0)`` when no lag has enough overlap or
    a segment is constant. Computed for all lags at once with an FFT and
    cumulative sums.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n_a, n_b = len(a), len(b)
    if min(n_a, n_b) < 2:
        return float("nan"), 0
    # sum_l a[l] * b[l - lag] for every lag via zero-padded FFT (no wrap-around)
    nfft = 1 << int(np.ceil(np.log2(n_a + n_b - 1)))
    circ = np.fft.irfft(np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(b, nfft)), nfft)
    lags = np.arange(-(n_b - 1), n_a)
    sab = circ[lags % nfft]
    ca = np.concatenate([[0.0], np.cumsum(a)])
    ca2 = np.concatenate([[0.0], np.cumsum(a * a)])
    cb = np.concatenate([[0.0], np.cumsum(b)])
    cb2 = np.concatenate([[0.0], np.cumsum(b * b)])
    lo = np.maximum(0, lags)
    hi = np.minimum(n_a, n_b + lags)
    n = hi - lo
    keep = (n >= max(2, min_overlap)) & (np.abs(lags) <= max_lag)
    if not keep.any():
        return float("nan"), 0
    lags, sab, lo, hi, n = lags[keep], sab[keep], lo[keep], hi[keep], n[keep]
    sa = ca[hi] - ca[lo]
    sa2 = ca2[hi] - ca2[lo]
    sb = cb[hi - lags] - cb[lo - lags]
    sb2 = cb2[hi - lags] - cb2[lo - lags]
    cov = sab - sa * sb / n
    var = (sa2 - sa * sa / n) * (sb2 - sb * sb / n)
    with np.errstate(invalid="ignore", divide="ignore"):
        ncc = np.where(var > 1e-9, cov / np.sqrt(np.maximum(var, 1e-300)), np.nan)
    if np.all(np.isnan(ncc)):
        return float("nan"), 0
    best = int(np.nanargmax(ncc))
    return float(np.clip(ncc[best], -1.0, 1.0)), int(lags[best])


# ------------------------------------------------------------------ pairs

@dataclass
class ClipPrint:
    path: str
    sha256: str
    video: Optional[np.ndarray]
    envelope: Optional[np.ndarray]


@dataclass
class Pair:
    clip_a: str
    clip_b: str
    verdict: str
    video_distance: Optional[float]
    audio_ncc: Optional[float]
    audio_lag_s: Optional[float]


def fingerprint(path: str, n_frames: int = 8, hash_size: int = 8) -> ClipPrint:
    audio = decode_audio(path)
    env = audio_envelope(audio) if audio is not None else None
    return ClipPrint(path, sha256_file(path), video_signature(path, n_frames, hash_size),
                     env if env is not None and env.size else None)


def compare(a: ClipPrint, b: ClipPrint, video_threshold: float = 6.0,
            audio_threshold: float = 0.9, max_lag_s: float = 2.0,
            min_overlap: float = 0.5, min_duration_ratio: float = 0.5,
            hop_s: float = 0.01) -> Pair:
    if a.sha256 == b.sha256:
        return Pair(a.path, b.path, "exact", 0.0, 1.0, 0.0)
    vd = (signature_distance(a.video, b.video)
          if a.video is not None and b.video is not None else None)
    ncc = lag = None
    if a.envelope is not None and b.envelope is not None:
        short, long_ = sorted((len(a.envelope), len(b.envelope)))
        if long_ and short / long_ >= min_duration_ratio:
            value, lag_frames = envelope_ncc(a.envelope, b.envelope,
                                             max_lag=int(round(max_lag_s / hop_s)),
                                             min_overlap=int(min_overlap * short))
            if not np.isnan(value):
                ncc, lag = value, lag_frames * hop_s
    v_sim = vd is not None and vd <= video_threshold
    a_sim = ncc is not None and ncc >= audio_threshold
    verdict = ("near_duplicate" if v_sim and a_sim else
               "audio_only" if a_sim else "video_only" if v_sim else "distinct")
    return Pair(a.path, b.path, verdict,
                None if vd is None else round(vd, 3),
                None if ncc is None else round(ncc, 4),
                None if lag is None else round(lag, 3))


def find_duplicates(prints: Sequence[ClipPrint], report_video_only: bool = False,
                    **kwargs) -> List[Pair]:
    pairs = []
    for i in range(len(prints)):
        for j in range(i + 1, len(prints)):
            p = compare(prints[i], prints[j], **kwargs)
            if p.verdict == "distinct" or (p.verdict == "video_only" and not report_video_only):
                continue
            pairs.append(p)
    return pairs


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Exact / near-duplicate clip finder.")
    ap.add_argument("--clips", nargs="+", required=True, help="files or glob patterns")
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path)
    ap.add_argument("--frames", type=int, default=8, help="frames hashed per clip")
    ap.add_argument("--hash-size", type=int, default=8, help="aHash side (8 -> 64 bits)")
    ap.add_argument("--video-threshold", type=float, default=6.0,
                    help="max mean Hamming distance (bits) for 'video similar'")
    ap.add_argument("--audio-threshold", type=float, default=0.9,
                    help="min envelope NCC for 'audio similar'")
    ap.add_argument("--max-lag", type=float, default=2.0, help="seconds")
    ap.add_argument("--min-overlap", type=float, default=0.5,
                    help="minimum overlap as a fraction of the shorter clip")
    ap.add_argument("--min-duration-ratio", type=float, default=0.5)
    ap.add_argument("--report-video-only", action="store_true")
    ap.add_argument("--fail-on-duplicates", action="store_true",
                    help="exit 1 if any exact / near_duplicate pair is found")
    args = ap.parse_args(argv)

    clips: List[str] = []
    for pattern in args.clips:
        matches = sorted(glob.glob(pattern))
        clips.extend(matches if matches else [pattern])
    missing = [c for c in clips if not Path(c).is_file()]
    if missing:
        print(f"ERROR: not found: {missing[:5]}", file=sys.stderr)
        return 2
    prints = [fingerprint(c, args.frames, args.hash_size) for c in clips]
    pairs = find_duplicates(prints, report_video_only=args.report_video_only,
                            video_threshold=args.video_threshold,
                            audio_threshold=args.audio_threshold,
                            max_lag_s=args.max_lag, min_overlap=args.min_overlap,
                            min_duration_ratio=args.min_duration_ratio)
    with open(args.out_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(Pair.__dataclass_fields__))
        w.writeheader()
        for p in pairs:
            w.writerow({k: ("" if v is None else v) for k, v in asdict(p).items()})
    counts: Dict[str, int] = defaultdict(int)
    for p in pairs:
        counts[p.verdict] += 1
    summary = {"clips": len(clips), "pairs_reported": len(pairs),
               "by_verdict": dict(counts),
               "no_video": [p.path for p in prints if p.video is None],
               "no_audio": [p.path for p in prints if p.envelope is None],
               "thresholds": {k: getattr(args, k) for k in (
                   "frames", "hash_size", "video_threshold", "audio_threshold",
                   "max_lag", "min_overlap", "min_duration_ratio")}}
    if args.summary_json:
        args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    bad = counts.get("exact", 0) + counts.get("near_duplicate", 0)
    return 1 if args.fail_on_duplicates and bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
