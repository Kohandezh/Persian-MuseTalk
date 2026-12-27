#!/usr/bin/env python3
"""
Validate the per-clip provenance / consent register (``provenance.csv``).

Every clip that enters training or evaluation must have a row here. The
schema (header of ``provenance_schema.csv``):

=====================  ========================================================
column                 rule
=====================  ========================================================
clip_id                required, unique, ``[A-Za-z0-9_.-]+``
speaker_id             required, pseudonymous: matches ``--speaker-id-pattern``
                       (default ``^SPK[0-9]{4,}$``); never a name or e-mail
session_id             required, ``[A-Za-z0-9_.-]+``
source_type            ``studio`` or ``licensed_external``
licence                required (licence / agreement identifier); scraped
                       sources are not allowed (see RECORDING_PROTOCOL_FA.md)
consent_form_id        required for every clip (signed form or licensor's
                       consent attestation)
consent_train          ``yes`` / ``no``
consent_eval           ``yes`` / ``no``  (at least one of train/eval = yes)
consent_publish_subset ``yes`` / ``no``
consent_commercial     ``yes`` / ``no``
recorded_at            ISO-8601 date or date-time, not in the future
raw_sha256             64 lowercase hex characters
processed_sha256       64 lowercase hex, or empty (warning: not processed yet)
notes                  free text (column required, value may be empty)
--- optional ---
in_public_subset       ``yes`` / ``no``; ``yes`` requires consent_publish_subset
raw_path               file to hash; relative paths resolve against ``--root``
processed_path         same, checked against processed_sha256
=====================  ========================================================

Cross-row rules: all rows sharing a ``consent_form_id`` must have the same
speaker and the same consent flags; ids listed in ``--withdrawn`` (speaker
or consent-form ids, one per line) must not appear. With ``--split-dir``,
every id in ``train.txt`` / ``val.txt`` must have ``consent_train=yes`` and
every id in ``test.txt`` ``consent_eval=yes``.

Usage::

    python datasets/persian/validate_provenance.py provenance.csv \\
        --root /data/persian --split-dir /data/persian/lists --json prov.json

Exit code 0 = no errors (warnings allowed), 1 = errors, 2 = unreadable input.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

REQUIRED_COLUMNS = (
    "clip_id", "speaker_id", "session_id", "source_type", "licence",
    "consent_form_id", "consent_train", "consent_eval",
    "consent_publish_subset", "consent_commercial", "recorded_at",
    "raw_sha256", "processed_sha256", "notes",
)
OPTIONAL_COLUMNS = ("in_public_subset", "raw_path", "processed_path")
CONSENT_FLAGS = ("consent_train", "consent_eval", "consent_publish_subset",
                 "consent_commercial")
SOURCE_TYPES = ("studio", "licensed_external")
YES_NO = ("yes", "no")
DEFAULT_SPEAKER_RE = r"^SPK[0-9]{4,}$"
ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
FORBIDDEN_LICENCES = {"", "none", "unknown", "scraped", "youtube", "n/a", "na"}


@dataclass
class Issue:
    level: str          # "error" | "warning"
    line: int           # CSV line number (header = 1); 0 for file-level
    clip_id: str
    message: str


@dataclass
class ProvenanceReport:
    rows: int = 0
    errors: List[Issue] = field(default_factory=list)
    warnings: List[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def add(self, level: str, line: int, clip_id: str, message: str) -> None:
        (self.errors if level == "error" else self.warnings).append(
            Issue(level, line, clip_id, message))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_recorded_at(value: str) -> Optional[datetime]:
    """Accept ``YYYY-MM-DD`` or an ISO-8601 date-time (offset optional)."""
    try:
        if len(value) == 10:
            d = date.fromisoformat(value)
            return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def read_rows(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        header = [h.strip() for h in (reader.fieldnames or [])]
        rows = [{(k or "").strip(): (v or "").strip() for k, v in rec.items()}
                for rec in reader]
    return header, rows


def read_id_list(path: Path) -> List[str]:
    """One id per line; blank lines and ``#`` comments are skipped. A
    ``.json`` suffix (MuseTalk meta-list style) is stripped."""
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        token = line.split()[0]
        ids.append(token[:-5] if token.endswith(".json") else token)
    return ids


def validate_rows(header: Sequence[str], rows: Sequence[Dict[str, str]],
                  root: Optional[Path] = None,
                  speaker_pattern: str = DEFAULT_SPEAKER_RE,
                  withdrawn: Iterable[str] = (),
                  split_lists: Optional[Dict[str, List[str]]] = None,
                  now: Optional[datetime] = None) -> ProvenanceReport:
    report = ProvenanceReport(rows=len(rows))
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        report.add("error", 1, "", f"missing required column(s): {', '.join(missing)}")
        return report
    speaker_re = re.compile(speaker_pattern)
    withdrawn = {w.strip() for w in withdrawn if w.strip()}
    now = now or datetime.now(timezone.utc)
    root = root or Path(".")

    first_line: Dict[str, int] = {}
    by_form: Dict[str, Dict[str, object]] = {}
    consent_of: Dict[str, Dict[str, str]] = {}

    for idx, row in enumerate(rows):
        line = idx + 2
        cid = row.get("clip_id", "")

        def err(msg: str) -> None:
            report.add("error", line, cid, msg)

        def warn(msg: str) -> None:
            report.add("warning", line, cid, msg)

        # ids
        if not cid:
            err("clip_id is empty")
        elif not ID_RE.match(cid):
            err(f"clip_id {cid!r} has characters outside [A-Za-z0-9_.-]")
        elif cid in first_line:
            err(f"duplicate clip_id (first on line {first_line[cid]})")
        else:
            first_line[cid] = line
        spk = row.get("speaker_id", "")
        if not speaker_re.match(spk):
            err(f"speaker_id {spk!r} is not a pseudonymous id ({speaker_pattern})")
        if not ID_RE.match(row.get("session_id", "")):
            err("session_id is empty or malformed")

        # source / licence
        src = row.get("source_type", "")
        if src not in SOURCE_TYPES:
            err(f"source_type {src!r} not in {SOURCE_TYPES}")
        lic = row.get("licence", "")
        if lic.lower() in FORBIDDEN_LICENCES:
            err(f"licence {lic!r} is not an acceptable licence identifier")

        # consent
        form = row.get("consent_form_id", "")
        if not form:
            err("no consent_form_id: every clip needs recorded consent")
        flags = {}
        for flag in CONSENT_FLAGS:
            val = row.get(flag, "").lower()
            if val not in YES_NO:
                err(f"{flag}={row.get(flag, '')!r}, expected yes/no")
            flags[flag] = val
        if flags.get("consent_train") == "no" and flags.get("consent_eval") == "no":
            err("consent covers neither training nor evaluation")
        if "in_public_subset" in header:
            pub = row.get("in_public_subset", "").lower() or "no"
            if pub not in YES_NO:
                err(f"in_public_subset={row.get('in_public_subset')!r}, expected yes/no")
            elif pub == "yes" and flags.get("consent_publish_subset") != "yes":
                err("clip is in the public subset without publish consent")
        if spk in withdrawn or (form and form in withdrawn):
            err("speaker / consent form is on the withdrawal list: remove the clip")
        if form:
            seen = by_form.setdefault(form, {"speaker": spk, "flags": flags, "line": line})
            if seen["speaker"] != spk:
                err(f"consent_form_id {form} also used for speaker "
                    f"{seen['speaker']} (line {seen['line']})")
            elif seen["flags"] != flags:
                err(f"consent flags differ from line {seen['line']} for the "
                    f"same consent_form_id {form}")
        if cid:
            consent_of.setdefault(cid, flags)

        # date
        rec = parse_recorded_at(row.get("recorded_at", ""))
        if rec is None:
            err(f"recorded_at {row.get('recorded_at', '')!r} is not ISO-8601")
        elif rec > now:
            err("recorded_at is in the future")

        # hashes
        raw_sha = row.get("raw_sha256", "")
        proc_sha = row.get("processed_sha256", "")
        if not SHA_RE.match(raw_sha):
            err("raw_sha256 must be 64 lowercase hex characters")
        if not proc_sha:
            warn("processed_sha256 empty (clip not processed yet)")
        elif not SHA_RE.match(proc_sha):
            err("processed_sha256 must be 64 lowercase hex characters")
        for path_col, sha_col in (("raw_path", "raw_sha256"),
                                  ("processed_path", "processed_sha256")):
            rel = row.get(path_col, "")
            if not rel:
                continue
            path = Path(rel)
            path = path if path.is_absolute() else root / path
            if not path.is_file():
                err(f"{path_col} {rel!r} not found")
                continue
            actual = sha256_file(path)
            if actual != row.get(sha_col, ""):
                err(f"{sha_col} mismatch for {rel}: file is {actual}")

    if split_lists:
        need = {"train": "consent_train", "val": "consent_train", "test": "consent_eval"}
        for split, ids in split_lists.items():
            flag = need.get(split, "consent_eval")
            for cid in ids:
                if cid not in consent_of:
                    report.add("error", 0, cid, f"{split}.txt lists a clip with no provenance row")
                elif consent_of[cid].get(flag) != "yes":
                    report.add("error", 0, cid, f"{split}.txt lists a clip without {flag}")
    return report


def validate_file(path: Path, **kwargs) -> ProvenanceReport:
    header, rows = read_rows(path)
    return validate_rows(header, rows, **kwargs)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Validate the provenance/consent register.")
    ap.add_argument("csv", type=Path)
    ap.add_argument("--root", type=Path, help="base dir for relative raw_path/processed_path "
                    "(default: the CSV's directory)")
    ap.add_argument("--speaker-id-pattern", default=DEFAULT_SPEAKER_RE)
    ap.add_argument("--withdrawn", type=Path,
                    help="file of withdrawn speaker_id / consent_form_id values")
    ap.add_argument("--split-dir", type=Path,
                    help="dir with train.txt/val.txt/test.txt to cross-check consent")
    ap.add_argument("--json", type=Path, help="write the report as JSON")
    args = ap.parse_args(argv)

    try:
        header, rows = read_rows(args.csv)
        withdrawn = read_id_list(args.withdrawn) if args.withdrawn else []
        split_lists = None
        if args.split_dir:
            split_lists = {name: read_id_list(args.split_dir / f"{name}.txt")
                           for name in ("train", "val", "test")
                           if (args.split_dir / f"{name}.txt").is_file()}
            if not split_lists:
                raise OSError(f"no train.txt/val.txt/test.txt in {args.split_dir}")
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    report = validate_rows(header, rows, root=args.root or args.csv.parent,
                           speaker_pattern=args.speaker_id_pattern,
                           withdrawn=withdrawn, split_lists=split_lists)
    for issue in report.errors + report.warnings:
        print(f"{issue.level.upper()}: line {issue.line} {issue.clip_id}: {issue.message}")
    print(f"{report.rows} rows, {len(report.errors)} errors, "
          f"{len(report.warnings)} warnings -> {'OK' if report.ok else 'FAIL'}")
    if args.json:
        args.json.write_text(json.dumps(
            {"rows": report.rows, "ok": report.ok,
             "errors": [asdict(i) for i in report.errors],
             "warnings": [asdict(i) for i in report.warnings]},
            ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
