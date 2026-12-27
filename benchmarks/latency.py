"""
Persian-MuseTalk Benchmarks — End-to-End Latency (KPI-01)

Measure wall time from audio input to the completed video.
Report the output resolution and hardware alongside each measurement.

Two ways to measure:

1. In-process — pass any zero-argument callable to ``measure_latency``.
2. Command — time an external command per run::

       python -m benchmarks.latency \\
           --cmd "python my_infer.py --audio {audio} --out {out}" \\
           --audio sample_16k_mono.wav --runs 100 --json latency.json

   ``{audio}`` and ``{out}`` are substituted; each run gets a fresh output
   path and a run only counts as successful if the output file exists and
   is non-empty. Command mode includes process start-up and model loading,
   so it is NOT representative of a warm service — use it only when that
   is what is being measured, and say so in the report.
"""

import argparse
import json
import math
import os
import platform
import shlex
import statistics
import subprocess
import tempfile
import time
import wave
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional, Tuple

from benchmarks.targets import KPI_TARGETS

DEFAULT_RUNS = 100
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1


@dataclass
class LatencyReport:
    """Summary of a latency measurement (all times in milliseconds)."""

    runs_requested: int
    runs_succeeded: int
    warmup_runs: int
    samples_ms: List[float] = field(default_factory=list)
    mean_ms: Optional[float] = None
    std_ms: Optional[float] = None
    median_ms: Optional[float] = None
    p95_ms: Optional[float] = None
    min_ms: Optional[float] = None
    max_ms: Optional[float] = None
    ci95_half_width_ms: Optional[float] = None
    kpi_pass: Optional[bool] = None
    conditions: dict = field(default_factory=dict)


def check_audio_format(path: str) -> Tuple[int, int]:
    """Return ``(sample_rate, channels)`` of a PCM WAV file.

    Raises:
        ValueError: If the file is not a readable PCM WAV.
    """
    try:
        with wave.open(path, "rb") as wav:
            return wav.getframerate(), wav.getnchannels()
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"Not a readable PCM WAV file: {path}") from exc


def _percentile(sorted_values: List[float], q: float) -> float:
    """Linear-interpolation percentile of an already sorted list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def summarise(samples_ms: List[float], runs_requested: int,
              warmup_runs: int = 0, conditions: Optional[dict] = None
              ) -> LatencyReport:
    """Build a ``LatencyReport`` from successful per-run timings."""
    report = LatencyReport(
        runs_requested=runs_requested,
        runs_succeeded=len(samples_ms),
        warmup_runs=warmup_runs,
        samples_ms=list(samples_ms),
        conditions=conditions or {},
    )
    if not samples_ms:
        return report
    ordered = sorted(samples_ms)
    report.mean_ms = statistics.fmean(samples_ms)
    report.median_ms = statistics.median(samples_ms)
    report.min_ms, report.max_ms = ordered[0], ordered[-1]
    report.p95_ms = _percentile(ordered, 0.95)
    if len(samples_ms) > 1:
        report.std_ms = statistics.stdev(samples_ms)
        # Normal approximation; adequate for the default n = 100.
        report.ci95_half_width_ms = 1.96 * report.std_ms / math.sqrt(len(samples_ms))
    # The example protocol KPI is only judged on a complete set of consecutive runs.
    if report.runs_succeeded == runs_requested >= DEFAULT_RUNS:
        report.kpi_pass = KPI_TARGETS["KPI-01"].passes(report.mean_ms)
    return report


def measure_latency(run_once: Callable[[], object], runs: int = DEFAULT_RUNS,
                    warmup: int = 0, conditions: Optional[dict] = None
                    ) -> LatencyReport:
    """Time ``run_once`` for ``runs`` consecutive calls.

    A call that raises is recorded as a failed run (not timed). Warm-up
    calls are executed first and excluded from the statistics.
    """
    for _ in range(warmup):
        run_once()
    samples: List[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        try:
            run_once()
        except Exception:  # noqa: BLE001 — a failed run must not abort the series
            continue
        samples.append((time.perf_counter() - start) * 1000.0)
    return summarise(samples, runs, warmup, conditions)


def _command_runner(cmd_template: str, audio: str, out_dir: str) -> Callable[[], None]:
    """Create a callable that runs the command once and validates its output."""
    counter = {"n": 0}

    def run_once() -> None:
        counter["n"] += 1
        out_path = os.path.join(out_dir, f"run_{counter['n']:04d}.mp4")
        args = shlex.split(cmd_template.format(audio=audio, out=out_path))
        subprocess.run(args, check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        if not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
            raise RuntimeError(f"No output produced at {out_path}")

    return run_once


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="KPI-01 end-to-end latency")
    parser.add_argument("--cmd", required=True,
                        help="command template with {audio} and {out}")
    parser.add_argument("--audio", required=True, help="16 kHz mono WAV input")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--hardware", default="",
                        help="free-text hardware description for the report")
    parser.add_argument("--allow-nonstandard-audio", action="store_true")
    parser.add_argument("--json", help="write the report to this path")
    args = parser.parse_args(argv)

    sample_rate, channels = check_audio_format(args.audio)
    if (sample_rate, channels) != (DEFAULT_SAMPLE_RATE, DEFAULT_CHANNELS):
        if not args.allow_nonstandard_audio:
            parser.error(f"audio is {sample_rate} Hz / {channels} ch; the example protocol "
                         "requires 16 kHz mono")

    conditions = {
        "mode": "command (includes process start-up)",
        "command": args.cmd,
        "audio": os.path.basename(args.audio),
        "audio_sample_rate": sample_rate,
        "audio_channels": channels,
        "hardware": args.hardware,
        "host": platform.platform(),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with tempfile.TemporaryDirectory(prefix="persian-musetalk_latency_") as out_dir:
        report = measure_latency(_command_runner(args.cmd, args.audio, out_dir),
                                 runs=args.runs, warmup=args.warmup,
                                 conditions=conditions)

    payload = asdict(report)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text)
    return 0 if report.runs_succeeded == report.runs_requested else 1


if __name__ == "__main__":
    raise SystemExit(main())
