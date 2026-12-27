#!/usr/bin/env python3
"""
Speaker-independent train / val / test split for MuseTalk fine-tuning.

Input: a clip manifest CSV (normally the QC-passed, consented clips) with
columns ``clip_id, speaker_id, gender, duration_s`` and optionally
``accent`` and ``qc_passed`` (rows whose ``qc_passed`` is not
true/yes/1/pass are dropped).

Whole speakers are assigned to one split. The test split is filled first
until it has at least ``--test-min-speakers`` speakers **and**
``--test-min-hours`` hours, then val (``--val-min-*``); the remaining
speakers are training (by default >= 50 speakers and >= 10 h are required,
the go/no-go criteria). Speakers are drawn in a seeded random order,
always from the gender (or gender x accent with ``--stratify-accent``)
stratum that is most under-represented relative to its share of all
speakers, so each split keeps the population's gender balance.

Outputs in ``--out-dir``:

* ``train.txt``, ``val.txt``, ``test.txt`` -- MuseTalk meta-list style:
  one ``<clip_id>.json`` per line (the meta file name under ``meta_root``).
  The first line is a ``#`` header because MuseTalk's ``PortraitDataset``
  skips the first line of every list file.
* ``split_manifest.json`` -- seed, parameters, SHA-256 of the input and
  of each list file, per-split speakers / hours / gender / accent counts.

The run fails (exit 1) if a target cannot be met, if any speaker would
appear in two splits, or if a speaker has inconsistent gender/accent.

Usage::

    python datasets/persian/split.py clips.csv --out-dir lists --seed 20261014
"""

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SPLITS = ("train", "val", "test")
TRUE_VALUES = {"true", "yes", "1", "pass", "passed"}


class SplitError(RuntimeError):
    """Targets cannot be met or an invariant is violated."""


@dataclass
class Speaker:
    speaker_id: str
    gender: str
    accent: str
    clips: List[str] = field(default_factory=list)
    seconds: float = 0.0


def load_manifest(path: Path) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = [{k.strip(): (v or "").strip() for k, v in r.items()}
                for r in csv.DictReader(fh)]
    return rows


def build_speakers(rows: Sequence[Dict[str, str]]) -> Dict[str, Speaker]:
    """Group clips by speaker; validates required fields and consistency."""
    speakers: Dict[str, Speaker] = {}
    seen_clips = set()
    for i, r in enumerate(rows, start=2):
        if "qc_passed" in r and r["qc_passed"].lower() not in TRUE_VALUES:
            continue
        for col in ("clip_id", "speaker_id", "gender", "duration_s"):
            if not r.get(col):
                raise SplitError(f"line {i}: missing {col}")
        cid, sid = r["clip_id"], r["speaker_id"]
        if cid in seen_clips:
            raise SplitError(f"line {i}: duplicate clip_id {cid}")
        seen_clips.add(cid)
        try:
            dur = float(r["duration_s"])
        except ValueError as exc:
            raise SplitError(f"line {i}: bad duration_s {r['duration_s']!r}") from exc
        gender, accent = r["gender"].lower(), (r.get("accent") or "unknown").lower()
        spk = speakers.setdefault(sid, Speaker(sid, gender, accent))
        if (spk.gender, spk.accent) != (gender, accent):
            raise SplitError(f"line {i}: speaker {sid} has inconsistent gender/accent "
                             f"({spk.gender}/{spk.accent} vs {gender}/{accent})")
        spk.clips.append(cid)
        spk.seconds += dur
    return speakers


def _stratum(spk: Speaker, by_accent: bool) -> Tuple[str, ...]:
    return (spk.gender, spk.accent) if by_accent else (spk.gender,)


def _take(buckets: Dict[tuple, List[Speaker]], share: Dict[tuple, float],
          min_speakers: int, min_hours: float, name: str) -> List[Speaker]:
    """Draw speakers stratum by stratum until both targets are met."""
    chosen: List[Speaker] = []
    count = Counter()
    hours = 0.0
    while len(chosen) < min_speakers or hours < min_hours:
        open_strata = [s for s in sorted(buckets) if buckets[s]]
        if not open_strata:
            raise SplitError(
                f"{name}: ran out of speakers at {len(chosen)} speakers / "
                f"{hours:.2f} h (need >= {min_speakers} speakers and >= {min_hours} h)")
        k = len(chosen) + 1
        best = max(open_strata, key=lambda s: share[s] * k - count[s])
        spk = buckets[best].pop(0)
        chosen.append(spk)
        count[best] += 1
        hours += spk.seconds / 3600
    return chosen


def split_speakers(speakers: Dict[str, Speaker], seed: int = 0,
                   test_min_speakers: int = 20, test_min_hours: float = 2.0,
                   val_min_speakers: int = 5, val_min_hours: float = 0.5,
                   min_train_speakers: int = 1, min_train_hours: float = 0.0,
                   stratify_accent: bool = False) -> Dict[str, List[Speaker]]:
    rng = random.Random(seed)
    buckets: Dict[tuple, List[Speaker]] = defaultdict(list)
    for sid in sorted(speakers):
        buckets[_stratum(speakers[sid], stratify_accent)].append(speakers[sid])
    total = sum(len(v) for v in buckets.values())
    if total == 0:
        raise SplitError("no speakers in the manifest")
    share = {s: len(v) / total for s, v in buckets.items()}
    for s in sorted(buckets):
        rng.shuffle(buckets[s])
    test = _take(buckets, share, test_min_speakers, test_min_hours, "test")
    val = _take(buckets, share, val_min_speakers, val_min_hours, "val")
    train = [spk for s in sorted(buckets) for spk in buckets[s]]
    train_hours = sum(s.seconds for s in train) / 3600
    if len(train) < min_train_speakers or train_hours < min_train_hours:
        raise SplitError(f"train: {len(train)} speakers / {train_hours:.2f} h left "
                         f"(need >= {min_train_speakers} speakers and "
                         f">= {min_train_hours} h)")
    splits = {"train": train, "val": val, "test": test}
    assert_speaker_disjoint(splits)
    return splits


def assert_speaker_disjoint(splits: Dict[str, Sequence[Speaker]]) -> None:
    """Raise SplitError if any speaker or clip occurs in two splits."""
    owner: Dict[str, str] = {}
    clip_owner: Dict[str, str] = {}
    for name in SPLITS:
        for spk in splits.get(name, ()):
            if spk.speaker_id in owner and owner[spk.speaker_id] != name:
                raise SplitError(f"speaker {spk.speaker_id} in both "
                                 f"{owner[spk.speaker_id]} and {name}")
            owner[spk.speaker_id] = name
            for c in spk.clips:
                if c in clip_owner and clip_owner[c] != name:
                    raise SplitError(f"clip {c} in both {clip_owner[c]} and {name}")
                clip_owner[c] = name


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def list_text(name: str, speakers: Sequence[Speaker], seed: int, suffix: str) -> str:
    clips = sorted(c for spk in speakers for c in spk.clips)
    header = (f"# split={name} clips={len(clips)} seed={seed} "
              f"generated by datasets/persian/split.py (first line is skipped "
              f"by MuseTalk's loader)")
    return "\n".join([header] + [f"{c}{suffix}" for c in clips]) + "\n"


def describe(speakers: Sequence[Speaker]) -> dict:
    by_gender: Dict[str, Dict[str, float]] = defaultdict(lambda: {"speakers": 0, "hours": 0.0})
    by_accent: Dict[str, int] = Counter()
    for spk in speakers:
        by_gender[spk.gender]["speakers"] += 1
        by_gender[spk.gender]["hours"] += spk.seconds / 3600
        by_accent[spk.accent] += 1
    return {
        "speakers": len(speakers),
        "clips": sum(len(s.clips) for s in speakers),
        "hours": round(sum(s.seconds for s in speakers) / 3600, 4),
        "by_gender": {g: {"speakers": v["speakers"], "hours": round(v["hours"], 4)}
                      for g, v in sorted(by_gender.items())},
        "by_accent": dict(sorted(by_accent.items())),
        "speaker_ids": sorted(s.speaker_id for s in speakers),
    }


def write_outputs(splits: Dict[str, List[Speaker]], out_dir: Path, seed: int,
                  params: dict, input_sha: Optional[str], suffix: str = ".json") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "params": params, "input_sha256": input_sha,
                "list_format": f"first line '#' header, then one <clip_id>{suffix} per line",
                "splits": {}}
    for name in SPLITS:
        text = list_text(name, splits[name], seed, suffix)
        path = out_dir / f"{name}.txt"
        path.write_text(text, encoding="utf-8")
        info = describe(splits[name])
        info.update(list_file=path.name, list_sha256=sha256_bytes(text.encode("utf-8")))
        manifest["splits"][name] = info
    (out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Speaker-independent split (see module docstring).")
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261014)
    ap.add_argument("--test-min-speakers", type=int, default=20)
    ap.add_argument("--test-min-hours", type=float, default=2.0)
    ap.add_argument("--val-min-speakers", type=int, default=5)
    ap.add_argument("--val-min-hours", type=float, default=0.5)
    ap.add_argument("--min-train-speakers", type=int, default=50,
                    help="go/no-go: >= 50 training speakers (use smaller values for pilots)")
    ap.add_argument("--min-train-hours", type=float, default=10.0,
                    help="go/no-go: >= 10 h of training data")
    ap.add_argument("--stratify-accent", action="store_true")
    ap.add_argument("--suffix", default=".json",
                    help="appended to each clip_id in the lists (MuseTalk meta file)")
    args = ap.parse_args(argv)
    try:
        raw = args.manifest.read_bytes()
        speakers = build_speakers(load_manifest(args.manifest))
    except (OSError, SplitError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    params = {k: getattr(args, k) for k in (
        "test_min_speakers", "test_min_hours", "val_min_speakers", "val_min_hours",
        "min_train_speakers", "min_train_hours", "stratify_accent")}
    try:
        splits = split_speakers(speakers, args.seed, args.test_min_speakers,
                                args.test_min_hours, args.val_min_speakers,
                                args.val_min_hours, args.min_train_speakers,
                                args.min_train_hours, args.stratify_accent)
    except SplitError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    manifest = write_outputs(splits, args.out_dir, args.seed, params,
                             sha256_bytes(raw), args.suffix)
    for name in SPLITS:
        s = manifest["splits"][name]
        print(f"{name:5s} speakers={s['speakers']:4d} clips={s['clips']:6d} "
              f"hours={s['hours']:8.3f} gender={ {g: v['speakers'] for g, v in s['by_gender'].items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
