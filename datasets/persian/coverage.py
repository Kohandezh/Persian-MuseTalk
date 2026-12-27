#!/usr/bin/env python3
"""
Phoneme / viseme coverage check for the Persian recording script.

Parses the broad IPA column of ``recording_script_fa.tsv``, maps every
segment to a phoneme of the Persian inventory (Majidi & Ternes 1999,
*Handbook of the IPA*, pp. 124-125) and to one of 12 viseme classes, and
exits non-zero unless the script reaches the coverage thresholds:

* every one of the 23 consonants  >= ``--min-consonant`` (default 5)
* every one of the 6 vowels       >= ``--min-vowel``     (default 10)
* every viseme class V1 ... V11   >= ``--min-viseme``    (default 10)

Transcription conventions (see README.md, "Recording script"):

* segments: p b t d k ɡ ʔ m n f v s z ʃ ʒ x q h tʃ dʒ r j l / i e æ ɒ o u
  (``q`` stands for the merged ق/غ phoneme, also written ɣ elsewhere);
* ``tʃ`` and ``dʒ`` are single segments; write ``t.ʃ`` / ``d.ʒ`` for a
  genuine stop + fricative sequence inside a word;
* ``/ej/`` and ``/ow/`` are vowel + glide: ``ej`` = e + j, ``ow`` = o + w.
  ``w`` is accepted only directly after ``o``; it is reported separately
  (not one of the 23 consonants) and mapped to the rounded viseme V11;
* length / stress / syllable marks (``ː ˑ ˈ ˌ .``) and tie bars are
  ignored, so ``lː`` counts as one ``l``;
* ``-`` separates ezafe / clitics (``ketɒb-e``, ``xɒne-je``) and is a
  boundary like a space; ``|`` or ``‖`` marks a pause (viseme V0).

Usage::

    python datasets/persian/coverage.py                      # shipped script
    python datasets/persian/coverage.py --script my.tsv --json cov.json

Exit codes: 0 = all thresholds met, 1 = coverage below threshold,
2 = the script file is malformed (parse/lint errors).
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

DEFAULT_SCRIPT = Path(__file__).resolve().parent / "recording_script_fa.tsv"
SCRIPT_COLUMNS = ("sentence_id", "text_fa", "ipa", "notes")

CONSONANTS = ("p", "b", "t", "d", "k", "ɡ", "ʔ", "m", "n", "f", "v", "s", "z",
              "ʃ", "ʒ", "x", "q", "h", "tʃ", "dʒ", "r", "j", "l")
VOWELS = ("i", "e", "æ", "ɒ", "o", "u")
GLIDE_W = "w"          # second element of /ow/; not a separate phoneme here
SILENCE = "sil"

VISEME_CLASSES: "OrderedDict[str, tuple]" = OrderedDict([
    ("V0", (SILENCE,)),
    ("V1", ("p", "b", "m")),
    ("V2", ("f", "v")),
    ("V3", ("t", "d", "s", "z", "n", "l", "r")),
    ("V4", ("ʃ", "ʒ", "tʃ", "dʒ")),
    ("V5", ("k", "ɡ", "q", "x", "h", "ʔ")),
    ("V6", ("i", "j")),
    ("V7", ("e",)),
    ("V8", ("æ",)),
    ("V9", ("ɒ",)),
    ("V10", ("o",)),
    ("V11", ("u", GLIDE_W)),
])
VISEME_OF: Dict[str, str] = {seg: vis for vis, segs in VISEME_CLASSES.items()
                             for seg in segs}

MULTI_CHAR = ("tʃ", "dʒ")
# Accepted spellings that are normalised to the canonical symbol. In
# strict mode (used for the shipped script) they are rejected instead, so
# the script stays in one consistent transcription.
ALIASES = {
    "g": "ɡ",        # ASCII g -> IPA script g (U+0261)
    "ɣ": "q", "ɢ": "q", "ʁ": "q",
    "ɑ": "ɒ",
    "ʧ": "tʃ", "ʤ": "dʒ",
    "ɾ": "r",
    "ŋ": "n",        # [ŋ] before velars is an allophone of /n/
    "ʲ": "",
}
IGNORED = set("ːˑˈˌ.‿͜͡,;:!?،؛؟«»\"()[]/")
PAUSES = set("|‖")
SEPARATORS = set("-_")

PERSIAN_WORD_RE = re.compile(r"\S+")
LATIN_OR_DIGIT_RE = re.compile(r"[A-Za-z0-9۰-۹٠-٩]")
SENTENCE_ID_RE = re.compile(r"^fa\d{3,}$")


class IpaError(ValueError):
    """Raised for symbols outside the transcription conventions."""


def _canonical(symbol: str, strict: bool, word: str) -> str:
    if symbol in ALIASES:
        if strict:
            raise IpaError(f"non-canonical symbol {symbol!r} in {word!r} "
                           f"(use {ALIASES[symbol]!r})")
        return ALIASES[symbol]
    return symbol


def parse_word(word: str, strict: bool = True) -> List[str]:
    """Split one IPA word (no spaces) into segments.

    ``-`` and ``_`` are treated as boundaries, pauses become ``sil``.
    """
    segments: List[str] = []
    prev_in_word: Optional[str] = None
    i = 0
    while i < len(word):
        ch = word[i]
        if ch in IGNORED:
            i += 1
            continue
        if ch in SEPARATORS:
            prev_in_word = None
            i += 1
            continue
        if ch in PAUSES:
            segments.append(SILENCE)
            prev_in_word = None
            i += 1
            continue
        # Affricates: optional tie bar between the two halves.
        pair = word[i:i + 2]
        tied = word[i] + word[i + 2] if i + 2 < len(word) and word[i + 1] in "͜͡" else ""
        if pair in MULTI_CHAR:
            seg, step = pair, 2
        elif tied in MULTI_CHAR:
            seg, step = tied, 3
        else:
            seg, step = _canonical(ch, strict, word), 1
            if seg == "":
                i += 1
                continue
        if seg == GLIDE_W:
            if prev_in_word != "o":
                raise IpaError(f"'w' is only allowed in /ow/ (after o): {word!r}")
        elif seg not in VISEME_OF:
            raise IpaError(f"unknown IPA symbol {ch!r} (U+{ord(ch):04X}) in {word!r}")
        segments.append(seg)
        prev_in_word = seg
        i += step
    return segments


def parse_ipa(text: str, strict: bool = True) -> List[str]:
    """Return the segment sequence of an IPA string (words split on spaces)."""
    segments: List[str] = []
    for word in text.split():
        segments.extend(parse_word(word, strict=strict))
    return segments


def ipa_words(text: str) -> List[str]:
    """Whitespace tokens that carry at least one segment (pauses excluded)."""
    skip = IGNORED | PAUSES | SEPARATORS
    return [w for w in text.split() if any(c not in skip for c in w)]


def to_visemes(segments: Iterable[str]) -> List[str]:
    return [VISEME_OF[s] for s in segments]


def persian_words(text: str) -> List[str]:
    """Whitespace tokens of a Persian sentence (ZWNJ keeps compounds whole)."""
    return [w for w in PERSIAN_WORD_RE.findall(text)
            if any(c.isalpha() for c in w)]


@dataclass
class ScriptRow:
    line: int
    sentence_id: str
    text_fa: str
    ipa: str
    notes: str


def load_script(path: Path) -> List[ScriptRow]:
    """Read the TSV; lines starting with ``#`` are comments."""
    with open(path, encoding="utf-8", newline="") as fh:
        lines = [(n, l) for n, l in enumerate(fh, start=1)
                 if l.strip() and not l.lstrip().startswith("#")]
    if not lines:
        raise IpaError(f"{path}: empty script")
    reader = csv.reader([l for _, l in lines], delimiter="\t",
                        quoting=csv.QUOTE_NONE)
    header = next(reader)
    if tuple(h.strip() for h in header) != SCRIPT_COLUMNS:
        raise IpaError(f"{path}: header must be {list(SCRIPT_COLUMNS)} "
                       f"(tab-separated), got {header!r}")
    rows = []
    for (line_no, _), rec in zip(lines[1:], reader):
        rec = rec + [""] * (len(SCRIPT_COLUMNS) - len(rec))
        if len(rec) > len(SCRIPT_COLUMNS):
            raise IpaError(f"{path}:{line_no}: too many columns")
        rows.append(ScriptRow(line_no, *[c.strip() for c in rec]))
    return rows


def lint_script(rows: Sequence[ScriptRow], min_words: int = 6,
                max_words: int = 14, strict: bool = True) -> List[str]:
    """Structural checks; returns a list of human-readable problems."""
    problems: List[str] = []
    seen: Dict[str, int] = {}
    for row in rows:
        where = f"line {row.line} ({row.sentence_id or '?'})"
        if not SENTENCE_ID_RE.match(row.sentence_id):
            problems.append(f"{where}: sentence_id must look like fa001")
        if row.sentence_id in seen:
            problems.append(f"{where}: duplicate sentence_id (first on line "
                            f"{seen[row.sentence_id]})")
        seen.setdefault(row.sentence_id, row.line)
        if not row.text_fa or not row.ipa:
            problems.append(f"{where}: text_fa and ipa are required")
            continue
        if LATIN_OR_DIGIT_RE.search(row.text_fa):
            problems.append(f"{where}: text_fa contains Latin letters or digits "
                            f"(write numbers as words)")
        n_fa = len(persian_words(row.text_fa))
        if not min_words <= n_fa <= max_words:
            problems.append(f"{where}: {n_fa} words, expected {min_words}-{max_words}")
        try:
            parse_ipa(row.ipa, strict=strict)
        except IpaError as exc:
            problems.append(f"{where}: {exc}")
            continue
        n_ipa = len(ipa_words(row.ipa))
        if n_ipa != n_fa:
            problems.append(f"{where}: {n_ipa} IPA words vs {n_fa} Persian words "
                            f"(keep a 1:1 word alignment)")
    return problems


@dataclass
class CoverageReport:
    sentences: int
    words: int
    segments: int
    phonemes: Dict[str, int] = field(default_factory=dict)
    visemes: Dict[str, int] = field(default_factory=dict)
    glide_w: int = 0
    raising_candidates: List[str] = field(default_factory=list)


def compute_coverage(rows: Sequence[ScriptRow], strict: bool = True) -> CoverageReport:
    """Count phonemes and visemes. V0 counts pauses plus the leading and
    trailing silence of every sentence."""
    phon = Counter()
    vis = Counter()
    words = 0
    raising = []
    for row in rows:
        segs = parse_ipa(row.ipa, strict=strict)
        phon.update(s for s in segs if s != SILENCE)
        vis.update(to_visemes(segs))
        vis["V0"] += 2
        for w in ipa_words(row.ipa):
            words += 1
            if "ɒn" in w or "ɒːn" in w:
                raising.append(f"{row.sentence_id}:{w}")
    report = CoverageReport(
        sentences=len(rows), words=words,
        segments=sum(phon.values()),
        phonemes={p: phon.get(p, 0) for p in CONSONANTS + VOWELS},
        visemes={v: vis.get(v, 0) for v in VISEME_CLASSES},
        glide_w=phon.get(GLIDE_W, 0),
        raising_candidates=raising,
    )
    return report


def check_thresholds(report: CoverageReport, min_consonant: int = 5,
                     min_vowel: int = 10, min_viseme: int = 10) -> List[str]:
    failures = []
    for c in CONSONANTS:
        if report.phonemes[c] < min_consonant:
            failures.append(f"consonant /{c}/: {report.phonemes[c]} < {min_consonant}")
    for v in VOWELS:
        if report.phonemes[v] < min_vowel:
            failures.append(f"vowel /{v}/: {report.phonemes[v]} < {min_vowel}")
    for vis in list(VISEME_CLASSES)[1:]:
        if report.visemes[vis] < min_viseme:
            failures.append(f"viseme {vis}: {report.visemes[vis]} < {min_viseme}")
    return failures


def format_report(report: CoverageReport) -> str:
    out = [f"sentences={report.sentences} words={report.words} "
           f"segments={report.segments}", "", "phoneme  count"]
    for p in CONSONANTS + VOWELS:
        out.append(f"  {p:<6} {report.phonemes[p]:>5}")
    out.append(f"  (w in /ow/: {report.glide_w}, counted under V11)")
    out += ["", "viseme   count  members"]
    for vis, members in VISEME_CLASSES.items():
        out.append(f"  {vis:<6} {report.visemes[vis]:>5}  {' '.join(members)}")
    out += ["", f"/ɒn/ sites to re-check against the recording (Tehrani raising "
            f"ɒn→un): {len(report.raising_candidates)}"]
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--script", type=Path, default=DEFAULT_SCRIPT)
    ap.add_argument("--min-consonant", type=int, default=5)
    ap.add_argument("--min-vowel", type=int, default=10)
    ap.add_argument("--min-viseme", type=int, default=10)
    ap.add_argument("--min-words", type=int, default=6)
    ap.add_argument("--max-words", type=int, default=14)
    ap.add_argument("--min-sentences", type=int, default=60)
    ap.add_argument("--lenient", action="store_true",
                    help="accept alias symbols (ASCII g, ɣ, ɑ, ʧ ...) instead of failing")
    ap.add_argument("--json", type=Path, help="write the report here")
    args = ap.parse_args(argv)
    strict = not args.lenient

    try:
        rows = load_script(args.script)
    except (OSError, IpaError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    problems = lint_script(rows, args.min_words, args.max_words, strict=strict)
    if len(rows) < args.min_sentences:
        problems.append(f"{len(rows)} sentences < {args.min_sentences}")
    if problems:
        for p in problems:
            print(f"ERROR: {p}", file=sys.stderr)
        return 2

    report = compute_coverage(rows, strict=strict)
    failures = check_thresholds(report, args.min_consonant, args.min_vowel,
                                args.min_viseme)
    print(format_report(report))
    if args.json:
        payload = asdict(report)
        payload["failures"] = failures
        payload["thresholds"] = {"consonant": args.min_consonant,
                                 "vowel": args.min_vowel, "viseme": args.min_viseme}
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    if failures:
        print("\nFAIL:", file=sys.stderr)
        for f in failures:
            print(f"  {f}", file=sys.stderr)
        return 1
    print("\nPASS: all consonants, vowels and visemes V1-V11 meet the thresholds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
