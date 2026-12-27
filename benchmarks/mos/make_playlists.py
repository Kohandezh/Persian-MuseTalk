"""
Persian-MuseTalk Benchmarks — KPI-06 MOS study: blinded, randomised rater playlists

Input — a CSV (UTF-8, header row) or JSON list with one row per clip::

    clip_id, condition, path, speaker_id, sentence_id [, role] [, attention_question]

* ``path`` may also be called ``url``, ``file`` or ``src``. Relative paths
  are resolved against the clip list's directory.
* ``role`` is ``test`` (default), ``training`` (practice example shown
  before the session; never analysed), ``attention_low`` (e.g. a clip whose
  audio belongs to a different sentence — an attentive rater scores it low)
  or ``attention_high`` (e.g. an unprocessed real recording — scored high).
* ``attention_question`` (optional) is the question an attention check is
  scored on; default ``lipsync``.

Output (``--out STUDY``)::

    STUDY/PRIVATE_key.json                       opaque id -> condition (NEVER ship)
    STUDY/rater_codes.csv                        rater code -> manifest file (coordinator)
    STUDY/rater_bundle/index.html                the rating app (copy of rating_app.html)
    STUDY/rater_bundle/manifests/<CODE>.json     one blinded playlist per rater
    STUDY/rater_bundle/media/<opaque id>.<ext>   blinded copies of the clips

Only ``rater_bundle/`` is given to raters. Manifests contain opaque ids and
media paths only — no condition, clip id, speaker, sentence or attention flag.

Design (all randomness derives from ``--seed``; same inputs + seed => same files):

* every rater sees every test condition, ``--per-condition`` clips each
  (default: all). With a subset, clips are rotated across raters so each clip
  receives the same number of ratings (+/- 1);
* order is shuffled per rater such that two consecutive clips never share a
  ``sentence_id`` (so the same sentence never appears back-to-back from two
  conditions);
* all attention-check clips are inserted at random positions, spread over
  the session and never in the first two positions;
* training clips are shown first, are labelled as practice in the app and
  are not analysed.

Usage::

    python -m benchmarks.mos.make_playlists --clips clips.csv --out study/ \\
        --raters 24 --target persian_finetuned
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import os
import random
import re
import secrets
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Hashable, List, Optional, Sequence, Tuple

FORMAT_MANIFEST = "persian-musetalk-mos-manifest/1"
FORMAT_KEY = "persian-musetalk-mos-key/1"
FORMAT_RESULT = "persian-musetalk-mos-result/1"

ROLES = ("test", "training", "attention_low", "attention_high")
ATTENTION_ROLES = ("attention_low", "attention_high")
QUESTIONS = ("overall", "lipsync", "visual")
PRIMARY_QUESTION = "overall"
DEFAULT_TARGET = "persian_finetuned"
DEFAULT_ATTENTION_QUESTION = "lipsync"

# Pre-registered screening rules, written into the key file so that the
# analysis uses the thresholds fixed *before* data collection.
DEFAULT_SCREENING = {
    "attention_low_max": 2,        # attention_low clip must be rated <= 2
    "attention_high_min": 4,       # attention_high clip must be rated >= 4
    "max_attention_failures": 0,   # any failed check excludes the session
    "zero_variance_question": PRIMARY_QUESTION,
}

# Recommended design (README.md); shortfalls are reported as warnings.
RECOMMENDED_RATERS = 24
RECOMMENDED_CLIPS_PER_CONDITION = 30
RECOMMENDED_SPEAKERS = 10

KEY_FILENAME = "PRIVATE_key.json"
BUNDLE_DIRNAME = "rater_bundle"
APP_SOURCE = Path(__file__).with_name("rating_app.html")

_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O/1/I
_SRC_ALIASES = ("path", "url", "file", "src")
_URL_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


class StudyError(ValueError):
    """Invalid clip list or study parameters."""


@dataclass(frozen=True)
class Clip:
    """One row of the clip list."""

    clip_id: str
    condition: str
    src: str
    speaker_id: str = ""
    sentence_id: str = ""
    role: str = "test"
    attention_question: str = ""

    @property
    def adjacency_key(self) -> Tuple[str, str]:
        """Two clips with equal keys must not be played back-to-back."""
        if self.sentence_id:
            return ("sentence", self.sentence_id)
        return ("clip", self.clip_id)


@dataclass
class Study:
    """In-memory result of :func:`build_study`."""

    manifests: List[dict]
    key: dict
    media_plan: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    """opaque id -> (source path/URL, bundle-relative media path)"""
    warnings: List[str] = field(default_factory=list)


# --------------------------------------------------------------------- input

def _normalise_row(row: dict) -> Clip:
    data = {str(k).strip().lower(): ("" if v is None else str(v).strip())
            for k, v in row.items() if k is not None}
    src = next((data[k] for k in _SRC_ALIASES if data.get(k)), "")
    role = (data.get("role") or "test").lower()
    return Clip(
        clip_id=data.get("clip_id", ""),
        condition=data.get("condition", ""),
        src=src,
        speaker_id=data.get("speaker_id", ""),
        sentence_id=data.get("sentence_id", ""),
        role=role,
        attention_question=data.get("attention_question", "").lower(),
    )


def load_clips(path: str) -> List[Clip]:
    """Read a clip list from CSV or JSON (list, or ``{"clips": [...]}``)."""
    p = Path(path)
    if not p.is_file():
        raise StudyError(f"Clip list not found: {path}")
    if p.suffix.lower() == ".json":
        with p.open(encoding="utf-8") as fh:
            payload = json.load(fh)
        rows = payload.get("clips") if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            raise StudyError("JSON clip list must be a list or {\"clips\": [...]}")
    else:
        with p.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
    return [_normalise_row(r) for r in rows]


def validate_clips(clips: Sequence[Clip], target: str) -> List[str]:
    """Raise :class:`StudyError` on invalid input; return design warnings."""
    errors: List[str] = []
    seen = set()
    for i, c in enumerate(clips, start=1):
        where = f"row {i} ({c.clip_id or 'no clip_id'})"
        if not c.clip_id:
            errors.append(f"{where}: clip_id is empty")
        elif c.clip_id in seen:
            errors.append(f"{where}: duplicate clip_id")
        seen.add(c.clip_id)
        if c.role not in ROLES:
            errors.append(f"{where}: role must be one of {ROLES}, got {c.role!r}")
        if not c.src:
            errors.append(f"{where}: no path/url")
        if c.role == "test":
            if not c.condition:
                errors.append(f"{where}: condition is empty")
            if not c.speaker_id or not c.sentence_id:
                errors.append(f"{where}: test clips need speaker_id and sentence_id")
        if c.attention_question and c.attention_question not in QUESTIONS:
            errors.append(f"{where}: attention_question must be one of {QUESTIONS}")
    roles = Counter(c.role for c in clips)
    if roles["training"] < 1:
        errors.append("at least one clip with role=training is required "
                      "(practice example shown before rating)")
    if roles["attention_low"] < 1 or roles["attention_high"] < 1:
        errors.append("at least one attention_low and one attention_high clip are "
                      "required (e.g. mismatched-audio clip and a real recording)")
    test = [c for c in clips if c.role == "test"]
    conditions = sorted({c.condition for c in test if c.condition})
    if not conditions:
        errors.append("no test clips")
    elif target not in conditions:
        errors.append(f"target condition {target!r} not among test conditions {conditions}")
    if errors:
        raise StudyError("Invalid clip list:\n  - " + "\n  - ".join(errors))

    warnings: List[str] = []
    if len(conditions) < 2:
        warnings.append("only one test condition; include 'real' and the baseline "
                        "so the target is rated in context")
    for cond in conditions:
        cc = [c for c in test if c.condition == cond]
        speakers = {c.speaker_id for c in cc}
        if len(cc) < RECOMMENDED_CLIPS_PER_CONDITION:
            warnings.append(f"condition {cond!r}: {len(cc)} clips "
                            f"(< {RECOMMENDED_CLIPS_PER_CONDITION} recommended)")
        if len(speakers) < RECOMMENDED_SPEAKERS:
            warnings.append(f"condition {cond!r}: {len(speakers)} speakers "
                            f"(< {RECOMMENDED_SPEAKERS} recommended)")
    return warnings


# ------------------------------------------------------------- randomisation

def _digest(seed: int, *parts: object) -> bytes:
    msg = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return hmac.new(f"persian-musetalk-mos:{seed}".encode("utf-8"), msg, hashlib.sha256).digest()


def opaque_id(seed: int, *parts: object, length: int = 12) -> str:
    """Keyed hash: unguessable without the seed, reproducible with it."""
    return _digest(seed, *parts).hex()[:length]


def rater_code(seed: int, index: int) -> str:
    """Anonymous rater code such as ``R07-K3QF`` (index is 0-based)."""
    raw = _digest(seed, "rater-code", index)
    suffix = "".join(_CODE_ALPHABET[b % len(_CODE_ALPHABET)] for b in raw[:4])
    return f"R{index + 1:02d}-{suffix}"


def _feasible(counts: Counter, prev: Optional[Hashable]) -> bool:
    """Can the multiset be ordered with no equal neighbours, not starting with ``prev``?"""
    m = sum(counts.values())
    limit = (m + 1) // 2
    for k, c in counts.items():
        if c > limit or (k == prev and c > m // 2):
            return False
    return True


def constrained_shuffle(items: Sequence, key: Callable[[object], Hashable],
                        rng: random.Random) -> list:
    """Random order in which no two neighbours share ``key``.

    Greedy with a feasibility check at every step, so it never dead-ends.

    Raises:
        StudyError: If no such order exists (one key holds more than half).
    """
    pool = list(items)
    rng.shuffle(pool)
    counts = Counter(key(x) for x in pool)
    if not _feasible(counts, None):
        worst, n = counts.most_common(1)[0]
        raise StudyError(f"cannot avoid back-to-back repeats: {worst} occurs {n} "
                         f"times among {len(pool)} clips")
    out, prev = [], None
    while pool:
        order = list(range(len(pool)))
        rng.shuffle(order)
        for idx in order:
            k = key(pool[idx])
            if k == prev:
                continue
            counts[k] -= 1
            if _feasible(counts, k):
                break
            counts[k] += 1
        else:  # pragma: no cover — impossible while the invariant holds
            raise StudyError("internal error: constrained shuffle dead-ended")
        out.append(pool.pop(idx))
        prev = k
    return out


def insert_attention(order: List[Clip], checks: Sequence[Clip],
                     rng: random.Random) -> List[Clip]:
    """Insert attention checks spread over the session (not in positions 1–2)."""
    checks = list(checks)
    rng.shuffle(checks)
    n, a = len(order), len(checks)
    lo = 2 if n >= a + 2 else (1 if n >= a else 0)
    span = list(range(lo, n + 1))           # gap g = insert before order[g]
    gaps: Dict[int, Clip] = {}
    for j, check in enumerate(checks):
        seg = span[j * len(span) // a:(j + 1) * len(span) // a] or span
        cands = [g for g in seg if g not in gaps]
        rng.shuffle(cands)

        def ok(g: int) -> bool:
            k = check.adjacency_key
            return ((g == 0 or order[g - 1].adjacency_key != k)
                    and (g == n or order[g].adjacency_key != k)
                    and (g - 1) not in gaps and (g + 1) not in gaps)

        chosen = next((g for g in cands if ok(g)), None)
        if chosen is None:
            chosen = next((g for g in span if g not in gaps and ok(g)), None)
        if chosen is None:
            raise StudyError("cannot place attention checks without breaking the "
                             "no-back-to-back rule; add more test clips")
        gaps[chosen] = check
    out: List[Clip] = []
    for g in range(n + 1):
        if g in gaps:
            out.append(gaps[g])
        if g < n:
            out.append(order[g])
    return out


# --------------------------------------------------------------------- build

def _is_url(src: str) -> bool:
    return bool(_URL_RE.match(src))


def _revealing_terms(clips: Sequence[Clip]) -> List[str]:
    terms = {c.condition.lower() for c in clips if c.role == "test" and len(c.condition) >= 3}
    terms.update({"attention", "mismatch", "baseline", "finetune", "fine_tune", "musetalk"})
    return sorted(terms)


def check_blinding(clips: Sequence[Clip], media_mode: str) -> List[str]:
    """Return problems that would let a rater infer the condition from files."""
    problems: List[str] = []
    rated = [c for c in clips if c.role != "training"]
    if media_mode == "reference":
        terms = _revealing_terms(clips)
        for c in rated:
            low = c.src.lower()
            hit = [t for t in terms if t in low]
            if hit:
                problems.append(f"{c.clip_id}: path/URL {c.src!r} contains {hit}")
    exts = {}
    for c in rated:
        ext = Path(c.src.split("?")[0]).suffix.lower()
        exts.setdefault(ext, set()).add(c.condition if c.role == "test" else c.role)
    if len(exts) > 1:
        problems.append("clips use different file types "
                        f"{ {k: sorted(v) for k, v in exts.items()} }; re-encode all "
                        "clips with identical settings")
    return problems


def build_study(clips: Sequence[Clip], n_raters: int, seed: int, *,
                per_condition: Optional[int] = None,
                target: str = DEFAULT_TARGET,
                break_every: int = 15,
                screening: Optional[dict] = None,
                study_id: Optional[str] = None,
                media_mode: str = "copy",
                allow_revealing_paths: bool = False,
                clip_list_sha256: str = "") -> Study:
    """Create rater manifests and the private key (pure; writes nothing)."""
    if n_raters < 1:
        raise StudyError("--raters must be >= 1")
    if media_mode not in ("copy", "link", "reference"):
        raise StudyError("media_mode must be copy, link or reference")
    warnings = validate_clips(clips, target)
    if n_raters < RECOMMENDED_RATERS:
        warnings.append(f"{n_raters} rater playlists (< {RECOMMENDED_RATERS} recommended; "
                        "KPI-06 needs >= 20 *valid* raters after exclusions)")
    problems = check_blinding(clips, media_mode)
    if problems and not allow_revealing_paths:
        raise StudyError("Blinding check failed:\n  - " + "\n  - ".join(problems)
                         + "\nUse --media-mode copy (default) and identical encodings, "
                           "or --allow-revealing-paths to override.")
    warnings.extend(f"blinding: {p}" for p in problems)

    sid = study_id or f"KPI06-{opaque_id(seed, 'study', *sorted(c.clip_id for c in clips), length=8)}"
    screen = dict(DEFAULT_SCREENING)
    screen.update(screening or {})

    ids: Dict[str, str] = {}
    media_plan: Dict[str, Tuple[str, str]] = {}
    key_clips: Dict[str, dict] = {}
    for c in clips:
        oid = opaque_id(seed, "clip", c.clip_id)
        if oid in key_clips:
            raise StudyError(f"opaque id collision for {c.clip_id}; change --seed")
        ids[c.clip_id] = oid
        if media_mode == "reference":
            media = c.src
        else:
            ext = Path(c.src.split("?")[0]).suffix.lower() or ".mp4"
            media = f"media/{oid}{ext}"
        media_plan[oid] = (c.src, media)
        entry = {
            "clip_id": c.clip_id, "condition": c.condition, "role": c.role,
            "speaker_id": c.speaker_id, "sentence_id": c.sentence_id,
            "source": c.src, "media": media,
        }
        if c.role in ATTENTION_ROLES:
            entry["attention_question"] = c.attention_question or DEFAULT_ATTENTION_QUESTION
        key_clips[oid] = entry

    test = [c for c in clips if c.role == "test"]
    conditions = sorted({c.condition for c in test})
    by_cond = {cond: sorted((c for c in test if c.condition == cond), key=lambda c: c.clip_id)
               for cond in conditions}
    subset_rng = random.Random(f"{seed}/subset")
    for cond in conditions:
        subset_rng.shuffle(by_cond[cond])
    k = per_condition
    if k is not None:
        if k < 1:
            raise StudyError("--per-condition must be >= 1")
        short = {c: len(v) for c, v in by_cond.items() if len(v) < k}
        if short:
            raise StudyError(f"--per-condition {k} exceeds available clips: {short}")
    attention = sorted((c for c in clips if c.role in ATTENTION_ROLES), key=lambda c: c.clip_id)
    training = sorted((c for c in clips if c.role == "training"), key=lambda c: c.clip_id)

    manifests: List[dict] = []
    key_manifests: Dict[str, dict] = {}
    for r in range(n_raters):
        chosen: List[Clip] = []
        for cond in conditions:
            pool = by_cond[cond]
            kk = len(pool) if k is None else k
            start = (r * kk) % len(pool)
            chosen.extend(pool[(start + j) % len(pool)] for j in range(kk))
        rng = random.Random(f"{seed}/order/{r}")
        order = constrained_shuffle(chosen, key=lambda c: c.adjacency_key, rng=rng)
        order = insert_attention(order, attention, rng)
        train = list(training)
        rng.shuffle(train)
        code = rater_code(seed, r)
        mid = f"m_{opaque_id(seed, 'manifest', r, length=10)}"
        manifests.append({
            "format": FORMAT_MANIFEST,
            "study_id": sid,
            "manifest_id": mid,
            "rater_code": code,
            "questions": list(QUESTIONS),
            "primary_question": PRIMARY_QUESTION,
            "break_every": int(break_every),
            "training": [{"item_id": ids[c.clip_id], "src": media_plan[ids[c.clip_id]][1]}
                         for c in train],
            "items": [{"item_id": ids[c.clip_id], "src": media_plan[ids[c.clip_id]][1]}
                      for c in order],
        })
        key_manifests[mid] = {
            "rater_code": code,
            "file": f"manifests/{code}.json",
            "items": [ids[c.clip_id] for c in order],
            "training": [ids[c.clip_id] for c in train],
        }

    key = {
        "format": FORMAT_KEY,
        "PRIVATE": "Maps opaque item ids to conditions. Never give this file to raters.",
        "study_id": sid,
        "seed": seed,
        "generator": {
            "script": "benchmarks/mos/make_playlists.py",
            "n_raters": n_raters,
            "per_condition": k,
            "media_mode": media_mode,
            "break_every": int(break_every),
            "clip_list_sha256": clip_list_sha256,
        },
        "target_condition": target,
        "conditions": conditions,
        "questions": list(QUESTIONS),
        "primary_question": PRIMARY_QUESTION,
        "screening": screen,
        "clips": key_clips,
        "manifests": key_manifests,
        "design_warnings": warnings,
    }
    return Study(manifests=manifests, key=key, media_plan=media_plan, warnings=warnings)


# --------------------------------------------------------------------- write

def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def write_study(study: Study, out_dir: str, *, key_path: Optional[str] = None,
                clips_base_dir: str = ".", media_mode: str = "copy",
                force: bool = False) -> Dict[str, str]:
    """Write bundle, key and rater code list. Returns the important paths."""
    out = Path(out_dir)
    bundle = out / BUNDLE_DIRNAME
    key_file = Path(key_path) if key_path else out / KEY_FILENAME
    if _is_within(key_file, bundle):
        raise StudyError(f"key file {key_file} must not be inside the rater bundle {bundle}")
    if key_file.exists() and not force:
        raise StudyError(f"{key_file} already exists; overwriting it would orphan any "
                         "manifests already handed out. Use --force to replace.")
    (bundle / "manifests").mkdir(parents=True, exist_ok=True)

    if media_mode in ("copy", "link"):
        (bundle / "media").mkdir(exist_ok=True)
        base = Path(clips_base_dir)
        for oid, (src, media) in sorted(study.media_plan.items()):
            if _is_url(src):
                raise StudyError(f"cannot {media_mode} a URL ({src}); download the clip "
                                 "first or use --media-mode reference")
            source = Path(src) if os.path.isabs(src) else base / src
            if not source.is_file():
                raise StudyError(f"media file not found: {source}")
            dest = bundle / media
            if dest.exists():
                dest.unlink()
            if media_mode == "link":
                try:
                    os.link(source, dest)
                    continue
                except OSError:
                    pass
            shutil.copyfile(source, dest)

    shutil.copyfile(APP_SOURCE, bundle / "index.html")
    for m in study.manifests:
        with (bundle / "manifests" / f"{m['rater_code']}.json").open("w", encoding="utf-8") as fh:
            json.dump(m, fh, ensure_ascii=False, indent=1)
            fh.write("\n")

    key_file.parent.mkdir(parents=True, exist_ok=True)
    with key_file.open("w", encoding="utf-8") as fh:
        json.dump(study.key, fh, ensure_ascii=False, indent=1)
        fh.write("\n")

    codes = out / "rater_codes.csv"
    with codes.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rater_code", "manifest_id", "manifest_file", "n_items", "n_training"])
        for m in study.manifests:
            w.writerow([m["rater_code"], m["manifest_id"], f"manifests/{m['rater_code']}.json",
                        len(m["items"]), len(m["training"])])
    return {"bundle": str(bundle), "key": str(key_file), "rater_codes": str(codes)}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="KPI-06 MOS: build blinded, randomised rater playlists")
    parser.add_argument("--clips", required=True, help="clip list (.csv or .json)")
    parser.add_argument("--out", required=True, help="study output directory")
    parser.add_argument("--raters", type=int, default=RECOMMENDED_RATERS,
                        help=f"number of rater playlists (default {RECOMMENDED_RATERS})")
    parser.add_argument("--per-condition", type=int, default=None,
                        help="test clips per condition per rater (default: all)")
    parser.add_argument("--seed", type=int, default=None,
                        help="randomisation seed (default: random; stored in the key)")
    parser.add_argument("--target", default=DEFAULT_TARGET,
                        help=f"condition judged for KPI-06 (default {DEFAULT_TARGET})")
    parser.add_argument("--study-id", default=None)
    parser.add_argument("--break-every", type=int, default=15,
                        help="offer a break after this many clips (0 = never)")
    parser.add_argument("--media-mode", choices=("copy", "link", "reference"), default="copy",
                        help="copy/hard-link clips under opaque names (default) or "
                             "reference the original paths/URLs")
    parser.add_argument("--key", default=None,
                        help=f"private key path (default OUT/{KEY_FILENAME}; "
                             "must be outside the rater bundle)")
    parser.add_argument("--attention-low-max", type=int, default=DEFAULT_SCREENING["attention_low_max"])
    parser.add_argument("--attention-high-min", type=int, default=DEFAULT_SCREENING["attention_high_min"])
    parser.add_argument("--max-attention-failures", type=int,
                        default=DEFAULT_SCREENING["max_attention_failures"])
    parser.add_argument("--allow-revealing-paths", action="store_true",
                        help="do not fail when file names/types could reveal the condition")
    parser.add_argument("--force", action="store_true", help="overwrite an existing key")
    args = parser.parse_args(argv)

    seed = args.seed if args.seed is not None else secrets.randbits(48)
    try:
        clips = load_clips(args.clips)
        study = build_study(
            clips, args.raters, seed,
            per_condition=args.per_condition, target=args.target,
            break_every=args.break_every, study_id=args.study_id,
            media_mode=args.media_mode, allow_revealing_paths=args.allow_revealing_paths,
            clip_list_sha256=_sha256_file(args.clips),
            screening={
                "attention_low_max": args.attention_low_max,
                "attention_high_min": args.attention_high_min,
                "max_attention_failures": args.max_attention_failures,
            },
        )
        paths = write_study(study, args.out, key_path=args.key,
                            clips_base_dir=str(Path(args.clips).resolve().parent),
                            media_mode=args.media_mode, force=args.force)
    except StudyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    n_items = len(study.manifests[0]["items"])
    print(f"study_id      {study.key['study_id']}")
    print(f"seed          {seed}   (keep private; re-run with --seed to reproduce)")
    print(f"raters        {len(study.manifests)} playlists, {n_items} rated clips each "
          f"(+{len(study.manifests[0]['training'])} training)")
    print(f"rater bundle  {paths['bundle']}   <- give ONLY this folder to raters")
    print(f"private key   {paths['key']}   <- never share")
    print(f"rater codes   {paths['rater_codes']}")
    for w in study.warnings:
        print(f"warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
