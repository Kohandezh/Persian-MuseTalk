"""
Persian-MuseTalk Benchmarks — KPI-06 MOS analysis

Inputs: a directory of result files exported by ``rating_app.html``
(searched recursively for ``*.json``) and the private key written by
``make_playlists.py``. Outputs a JSON report and a Markdown summary.

Method (README.md, "Analysis"):

1. **Screening** — rules are pre-registered in the key file. A result file is
   excluded if it belongs to another study, has an unknown manifest, a rater
   code that does not match its manifest, item ids that do not match the
   manifest, is incomplete, is a later session of a rater code that already
   has a complete session (duplicate rater code), fails an attention check,
   or has zero variance on the primary question. Re-exports of the same
   session (same ``session_id``) are collapsed first and are not exclusions.
2. **MOS** — per condition and question: mean of all valid ratings of test
   clips (attention and training clips are never included).
3. **95 % CI (primary)** — t-distribution over per-rater means
   (``mean ± t(0.975, n−1) · sd / √n``, n = raters), so each rater counts
   once and ratings by the same person are not treated as independent.
4. **95 % CI (secondary)** — two-way bootstrap that resamples raters and clips
   with replacement (percentile interval).
5. **KPI-06 verdict** for the target condition, primary question:
   ``PASS`` only if valid raters ≥ 20 and MOS > 4.0 (exact rational
   comparison, so 4.0 is not > 4.0); ``INSUFFICIENT_RATERS`` if fewer than
   20 valid raters; ``FAIL`` otherwise; ``NOT_MEASURED`` without data.
   Whether the CI lower bound exceeds 4.0 is reported alongside.

Usage::

    python -m benchmarks.mos.analyze_mos --results study/results \\
        --key study/PRIVATE_key.json --json mos_report.json --markdown mos_report.md
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):  # allow ``python benchmarks/mos/analyze_mos.py``
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.mos.make_playlists import (  # noqa: E402
    ATTENTION_ROLES, DEFAULT_SCREENING, FORMAT_KEY, FORMAT_RESULT,
    PRIMARY_QUESTION, QUESTIONS,
)
from benchmarks.targets import KPI_TARGETS  # noqa: E402

try:
    import numpy as np
except Exception:  # noqa: BLE001 — bootstrap is skipped without numpy
    np = None

KPI = KPI_TARGETS["KPI-06"]
DEFAULT_MIN_RATERS = 20
FORMAT_REPORT = "persian-musetalk-mos-report/1"
QUESTION_LABELS = {
    "overall": "Overall quality / naturalness (primary)",
    "lipsync": "Lip-sync with speech",
    "visual": "Visual quality",
}
EXCLUSION_RULES = (
    "wrong_study", "unknown_manifest", "rater_code_mismatch", "item_mismatch",
    "incomplete", "duplicate_rater_code", "failed_attention_check", "zero_variance",
)


class AnalysisError(ValueError):
    """Missing or invalid inputs."""


# ------------------------------------------------------- t distribution

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
              + a * math.log(x) + b * math.log1p(-x))
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t: float, df: float) -> float:
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def _t_ppf_fallback(p: float, df: float) -> float:
    """Quantile of Student's t by bisection on the exact CDF (no scipy)."""
    if not 0.0 < p < 1.0 or df <= 0:
        raise ValueError("p must be in (0, 1) and df > 0")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -_t_ppf_fallback(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while _t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


_STDTRIT: list = []


def _scipy_stdtrit():
    """``scipy.special.stdtrit`` if scipy is installed (imported lazily), else None."""
    if not _STDTRIT:
        try:
            from scipy.special import stdtrit
        except Exception:  # noqa: BLE001 — scipy is optional
            stdtrit = None
        _STDTRIT.append(stdtrit)
    return _STDTRIT[0]


def t_ppf(p: float, df: float) -> float:
    """Student's t quantile (scipy if available, exact built-in fallback otherwise)."""
    stdtrit = _scipy_stdtrit()
    if stdtrit is not None:
        return float(stdtrit(df, p))
    return _t_ppf_fallback(p, df)


def t_interval(values: Sequence[float], level: float = 0.95
               ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return ``(lower, upper, t_crit)`` for the mean of ``values``."""
    n = len(values)
    if n < 2:
        return None, None, None
    mean = statistics.fmean(values)
    sd = statistics.stdev(values)
    tc = t_ppf(0.5 + level / 2.0, n - 1)
    half = tc * sd / math.sqrt(n)
    return mean - half, mean + half, tc


def bootstrap_ci(matrix: Sequence[Sequence[Optional[float]]], n_boot: int = 2000,
                 seed: int = 0, level: float = 0.95
                 ) -> Tuple[Optional[float], Optional[float]]:
    """Two-way (rater × clip) bootstrap percentile CI of the mean rating.

    ``matrix[r][c]`` is rater r's rating of clip c, or None if not rated.
    Raters and clips are resampled independently with replacement; the
    statistic is the mean over all observed (rater, clip) cells, weighted by
    how often each rater and clip was drawn.
    """
    if np is None or n_boot <= 0:
        return None, None
    x = np.array([[np.nan if v is None else float(v) for v in row] for row in matrix], dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        return None, None
    mask = (~np.isnan(x)).astype(float)
    vals = np.nan_to_num(x)
    nr, nc = x.shape
    rng = np.random.default_rng(seed)
    wr = rng.multinomial(nr, np.full(nr, 1.0 / nr), size=n_boot).astype(float)
    wc = rng.multinomial(nc, np.full(nc, 1.0 / nc), size=n_boot).astype(float)
    num = ((wr @ vals) * wc).sum(axis=1)
    den = ((wr @ mask) * wc).sum(axis=1)
    ok = den > 0
    if ok.sum() < 0.9 * n_boot:
        return None, None
    means = num[ok] / den[ok]
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


# ------------------------------------------------------- loading

def load_key(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        raise AnalysisError(f"key file not found: {path}")
    with p.open(encoding="utf-8") as fh:
        key = json.load(fh)
    if key.get("format") != FORMAT_KEY:
        raise AnalysisError(f"{path} is not a MOS key file (format {key.get('format')!r})")
    return key


def load_results(results_dir: str) -> Tuple[List[dict], List[dict]]:
    """Return ``(sessions, unreadable)``; each session gets a ``_file`` field."""
    d = Path(results_dir)
    if not d.is_dir():
        raise AnalysisError(f"results directory not found: {results_dir}")
    sessions, unreadable = [], []
    for f in sorted(d.rglob("*.json")):
        rel = str(f.relative_to(d))
        try:
            with f.open(encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            unreadable.append({"file": rel, "error": f"not valid JSON: {exc}"})
            continue
        if not isinstance(data, dict) or data.get("format") != FORMAT_RESULT:
            unreadable.append({"file": rel, "error": "not a MOS result file"})
            continue
        data["_file"] = rel
        sessions.append(data)
    return sessions, unreadable


def _norm_code(code: object) -> str:
    return "".join(str(code or "").split()).upper()


def _valid_rating(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 5


def _n_rated(s: dict) -> int:
    return sum(1 for it in s.get("items") or []
               if isinstance(it, dict) and all(_valid_rating((it.get("ratings") or {}).get(q))
                                               for q in QUESTIONS))


# ------------------------------------------------------- screening

def screen_sessions(sessions: List[dict], key: dict, screening: dict) -> dict:
    """Apply the exclusion rules. Returns valid sessions and an audit trail."""
    # 1. Re-exports of the same session (e.g. backup + final download).
    by_session: Dict[str, List[dict]] = defaultdict(list)
    for s in sessions:
        by_session[str(s.get("session_id") or s["_file"])].append(s)
    unique, superseded = [], []
    for group in by_session.values():
        group.sort(key=lambda s: (_n_rated(s), bool(s.get("completed")),
                                  str(s.get("updated_at") or ""), s["_file"]), reverse=True)
        unique.append(group[0])
        superseded.extend({"file": s["_file"], "kept": group[0]["_file"]} for s in group[1:])

    clips = key["clips"]
    manifests = key["manifests"]
    reasons: Dict[str, List[str]] = {s["_file"]: [] for s in unique}
    details: Dict[str, dict] = {s["_file"]: {} for s in unique}

    # 2. Structural checks.
    for s in unique:
        r = reasons[s["_file"]]
        if s.get("study_id") != key["study_id"]:
            r.append("wrong_study")
        man = manifests.get(s.get("manifest_id"))
        if man is None:
            r.append("unknown_manifest")
            continue
        if _norm_code(s.get("rater_code")) != _norm_code(man["rater_code"]):
            r.append("rater_code_mismatch")
        items = [it for it in s.get("items") or [] if isinstance(it, dict)]
        ids = [it.get("item_id") for it in items]
        if sorted(ids) != sorted(man["items"]):
            r.append("item_mismatch")
        n_rated = _n_rated(s)
        if not s.get("completed") or n_rated < len(man["items"]):
            r.append("incomplete")
            details[s["_file"]]["rated_items"] = f"{n_rated}/{len(man['items'])}"

    # 3. Duplicate rater codes: the first complete session (by start time) counts.
    by_code: Dict[str, List[dict]] = defaultdict(list)
    for s in unique:
        rs = reasons[s["_file"]]
        if not any(x in rs for x in ("wrong_study", "unknown_manifest", "incomplete")):
            by_code[_norm_code(s.get("rater_code"))].append(s)
    for group in by_code.values():
        group.sort(key=lambda s: (str(s.get("started_at") or ""), str(s.get("finished_at") or ""),
                                  s["_file"]))
        for s in group[1:]:
            reasons[s["_file"]].append("duplicate_rater_code")
            details[s["_file"]]["first_session_file"] = group[0]["_file"]

    # 4. Attention checks and 5. zero variance (only for structurally sound sessions).
    attention_log: Dict[str, Counter] = defaultdict(Counter)
    for s in unique:
        rs = reasons[s["_file"]]
        if any(x in rs for x in ("wrong_study", "unknown_manifest", "item_mismatch", "incomplete")):
            continue
        failures = []
        primary = []
        for it in s["items"]:
            meta = clips.get(it.get("item_id"), {})
            ratings = it.get("ratings") or {}
            if meta.get("role") in ATTENTION_ROLES:
                q = meta.get("attention_question", "lipsync")
                v = ratings.get(q)
                if meta["role"] == "attention_low":
                    passed = v <= screening["attention_low_max"]
                else:
                    passed = v >= screening["attention_high_min"]
                attention_log[it["item_id"]]["pass" if passed else "fail"] += 1
                if not passed:
                    failures.append(f"{meta['role']} ({q}={v})")
            elif meta.get("role") == "test":
                primary.append(ratings.get(screening["zero_variance_question"]))
        if len(failures) > screening["max_attention_failures"]:
            rs.append("failed_attention_check")
            details[s["_file"]]["attention_failures"] = failures
        if len(primary) >= 2 and len(set(primary)) == 1:
            rs.append("zero_variance")
            details[s["_file"]]["constant_rating"] = primary[0]

    valid = [s for s in unique if not reasons[s["_file"]]]
    excluded = [{"file": s["_file"], "rater_code": s.get("rater_code"),
                 "reasons": reasons[s["_file"]], **details[s["_file"]]}
                for s in unique if reasons[s["_file"]]]
    counts = {rule: sum(1 for e in excluded if rule in e["reasons"]) for rule in EXCLUSION_RULES}
    attention_summary = {}
    for oid, c in sorted(attention_log.items()):
        meta = clips[oid]
        attention_summary[oid] = {
            "clip_id": meta["clip_id"], "role": meta["role"],
            "question": meta.get("attention_question", "lipsync"),
            "passed": c["pass"], "failed": c["fail"],
        }
    return {"valid": valid, "excluded": excluded, "superseded": superseded,
            "exclusion_counts": counts, "attention_checks": attention_summary}


# ------------------------------------------------------- statistics

def condition_stats(valid: List[dict], key: dict, n_boot: int = 2000,
                    seed: int = 0) -> Dict[str, Dict[str, dict]]:
    """Per condition and question: MOS, SD, n, t-CI over rater means, bootstrap CI."""
    clips = key["clips"]
    out: Dict[str, Dict[str, dict]] = {}
    for cond in key["conditions"]:
        out[cond] = {}
        for q in QUESTIONS:
            per_rater: Dict[str, List[int]] = defaultdict(list)
            cells: Dict[Tuple[str, str], List[int]] = defaultdict(list)
            for s in valid:
                code = _norm_code(s.get("rater_code"))
                for it in s["items"]:
                    meta = clips.get(it.get("item_id"), {})
                    if meta.get("role") != "test" or meta.get("condition") != cond:
                        continue
                    v = (it.get("ratings") or {}).get(q)
                    if _valid_rating(v):
                        per_rater[code].append(v)
                        cells[(code, it["item_id"])].append(v)
            ratings = [v for vs in per_rater.values() for v in vs]
            clip_ids = sorted({c for (_, c) in cells})
            entry = {
                "n_ratings": len(ratings),
                "n_raters": len(per_rater),
                "n_clips": len(clip_ids),
                "n_speakers": len({clips[c]["speaker_id"] for c in clip_ids}),
                "mos": None, "sd": None, "rater_mean_mos": None, "sd_rater_means": None,
                "ci95_t": None, "t_crit": None, "df": None, "ci95_bootstrap": None,
                "histogram": {str(k): ratings.count(k) for k in range(1, 6)},
                "sum_ratings": sum(ratings),
            }
            if ratings:
                entry["mos"] = sum(ratings) / len(ratings)
                entry["sd"] = statistics.stdev(ratings) if len(ratings) > 1 else None
                rmeans = [statistics.fmean(v) for v in per_rater.values()]
                entry["rater_mean_mos"] = statistics.fmean(rmeans)
                if len(rmeans) > 1:
                    entry["sd_rater_means"] = statistics.stdev(rmeans)
                    lo, hi, tc = t_interval(rmeans)
                    entry["ci95_t"] = [lo, hi]
                    entry["t_crit"] = tc
                    entry["df"] = len(rmeans) - 1
                raters = sorted(per_rater)
                matrix = [[(statistics.fmean(cells[(r, c)]) if (r, c) in cells else None)
                           for c in clip_ids] for r in raters]
                blo, bhi = bootstrap_ci(matrix, n_boot=n_boot, seed=seed)
                if blo is not None:
                    entry["ci95_bootstrap"] = [blo, bhi]
            out[cond][q] = entry
    return out


def kpi_verdict(entry: Optional[dict], target: str) -> dict:
    """KPI-06 verdict from the target condition's primary-question stats."""
    threshold = KPI.threshold
    base = {"kpi_id": "KPI-06", "target_condition": target, "question": PRIMARY_QUESTION,
            "threshold": threshold, "comparator": KPI.comparator,
            "min_valid_raters": DEFAULT_MIN_RATERS}
    if not entry or entry["n_ratings"] == 0:
        return {**base, "status": "NOT_MEASURED", "valid_raters": 0, "mos": None,
                "mos_gt_threshold": None, "ci95_t": None, "ci_lower_gt_threshold": None,
                "reason": "no valid ratings for the target condition"}
    n = entry["n_raters"]
    # Exact comparison on integer ratings: a MOS of exactly 4.0 is not > 4.0.
    mos_gt = Fraction(entry["sum_ratings"], entry["n_ratings"]) > Fraction(str(threshold))
    ci = entry["ci95_t"]
    ci_gt = None if ci is None else ci[0] > threshold
    if n < DEFAULT_MIN_RATERS:
        status = "INSUFFICIENT_RATERS"
        reason = (f"only {n} valid independent rater(s); the example protocol requires at least "
                  f"{DEFAULT_MIN_RATERS} — MOS is provisional")
    elif mos_gt:
        status = "PASS"
        reason = f"{n} valid raters >= {DEFAULT_MIN_RATERS} and MOS > {threshold}"
    else:
        status = "FAIL"
        reason = f"MOS {entry['mos']:.3f} is not > {threshold}"
    return {**base, "status": status, "valid_raters": n, "mos": entry["mos"],
            "mos_gt_threshold": mos_gt, "ci95_t": ci, "ci_lower_gt_threshold": ci_gt,
            "reason": reason}


# ------------------------------------------------------- driver

def analyze(results_dir: str, key_path: str, *, target: Optional[str] = None,
            n_boot: int = 2000, seed: int = 0,
            screening_overrides: Optional[dict] = None) -> dict:
    """Run screening, statistics and the KPI verdict; return the report dict."""
    key = load_key(key_path)
    sessions, unreadable = load_results(results_dir)

    prereg = dict(DEFAULT_SCREENING)
    prereg.update(key.get("screening") or {})
    screening = dict(prereg)
    deviations = []
    for k, v in (screening_overrides or {}).items():
        if v is not None and v != prereg.get(k):
            deviations.append(f"{k}: pre-registered {prereg.get(k)!r}, used {v!r}")
            screening[k] = v
    tgt = target or key.get("target_condition")
    if tgt != key.get("target_condition"):
        deviations.append(f"target_condition: pre-registered {key.get('target_condition')!r}, "
                          f"used {tgt!r}")
    if tgt not in key["conditions"]:
        raise AnalysisError(f"target condition {tgt!r} not in study conditions {key['conditions']}")

    screened = screen_sessions(sessions, key, screening)
    stats = condition_stats(screened["valid"], key, n_boot=n_boot, seed=seed)
    verdict = kpi_verdict(stats.get(tgt, {}).get(PRIMARY_QUESTION), tgt)

    warnings = []
    if not sessions:
        warnings.append(f"no result files found in {results_dir}")
    for cond, qs in stats.items():
        e = qs[PRIMARY_QUESTION]
        if e["mos"] is not None and abs(e["mos"] - e["rater_mean_mos"]) > 0.005:
            warnings.append(f"{cond}: raters contributed unequal numbers of ratings "
                            f"(grand mean {e['mos']:.3f} vs mean of rater means "
                            f"{e['rater_mean_mos']:.3f})")
    if deviations:
        warnings.append("analysis deviates from the pre-registered screening rules")

    return {
        "format": FORMAT_REPORT,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "study_id": key["study_id"],
        "verdict": verdict,
        "inputs": {
            "results_dir": str(results_dir),
            "key_file": Path(key_path).name,
            "files_read": len(sessions),
            "unreadable_files": unreadable,
            "manifests_issued": len(key["manifests"]),
        },
        "screening": {"rules": screening, "preregistered": prereg,
                      "deviations_from_preregistration": deviations},
        "sessions": {
            "unique_sessions": len(sessions) - len(screened["superseded"]),
            "valid": len(screened["valid"]),
            "valid_rater_codes": sorted(_norm_code(s.get("rater_code")) for s in screened["valid"]),
            "excluded": screened["excluded"],
            "superseded_exports": screened["superseded"],
        },
        "exclusion_counts": screened["exclusion_counts"],
        "attention_checks": screened["attention_checks"],
        "conditions": stats,
        "ci_methods": {
            "ci95_t": "Student t over per-rater means (n = raters, df = n-1)",
            "ci95_bootstrap": f"two-way rater x clip bootstrap, {n_boot} resamples, "
                              f"percentile, seed {seed}",
            "t_quantile_source": "scipy" if _scipy_stdtrit() is not None else "built-in",
        },
        "warnings": warnings,
    }


def _fmt(x: Optional[float], nd: int = 2) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _fmt_ci(ci: Optional[Sequence[float]]) -> str:
    return "—" if not ci else f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def to_markdown(report: dict) -> str:
    v = report["verdict"]
    lines = [
        f"# KPI-06 MOS report — study `{report['study_id']}`",
        "",
        f"**Verdict: {v['status']}** — {v['reason']}.",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Study rule | MOS {v['comparator']} {v['threshold']} from ≥ {v['min_valid_raters']} "
        "independent raters |",
        f"| Target condition / question | `{v['target_condition']}` / {QUESTION_LABELS[v['question']]} |",
        f"| Valid independent raters | {v['valid_raters']} |",
        f"| MOS (target) | {_fmt(v['mos'], 3)} |",
        f"| MOS > {v['threshold']} | {v['mos_gt_threshold']} |",
        f"| 95 % CI (t, rater means) | {_fmt_ci(v['ci95_t'])} |",
        f"| CI lower bound > {v['threshold']} | {v['ci_lower_gt_threshold']} |",
        f"| Result files read / unreadable | {report['inputs']['files_read']} / "
        f"{len(report['inputs']['unreadable_files'])} |",
        f"| Rater playlists issued | {report['inputs']['manifests_issued']} |",
        "",
    ]
    for q in QUESTIONS:
        lines += [
            f"## {QUESTION_LABELS[q]}",
            "",
            "| Condition | MOS | SD | 95 % CI (t, rater means) | 95 % CI (bootstrap) "
            "| Ratings | Raters | Clips | Speakers |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for cond, qs in report["conditions"].items():
            e = qs[q]
            mark = " (target)" if cond == v["target_condition"] else ""
            lines.append(
                f"| `{cond}`{mark} | {_fmt(e['mos'])} | {_fmt(e['sd'])} | {_fmt_ci(e['ci95_t'])} "
                f"| {_fmt_ci(e['ci95_bootstrap'])} | {e['n_ratings']} | {e['n_raters']} "
                f"| {e['n_clips']} | {e['n_speakers']} |")
        lines.append("")
    lines += ["## Exclusions", "",
              f"Unique sessions: {report['sessions']['unique_sessions']}; valid: "
              f"{report['sessions']['valid']}; re-exports collapsed: "
              f"{len(report['sessions']['superseded_exports'])}.", "",
              "| Rule | Sessions |", "|---|---|"]
    lines += [f"| {rule} | {n} |" for rule, n in report["exclusion_counts"].items()]
    if report["sessions"]["excluded"]:
        lines += ["", "| File | Rater code | Reasons |", "|---|---|---|"]
        lines += [f"| `{e['file']}` | {e['rater_code']} | {', '.join(e['reasons'])} |"
                  for e in report["sessions"]["excluded"]]
    if report["attention_checks"]:
        lines += ["", "Attention checks (structurally valid sessions):", "",
                  "| Check clip | Type | Question | Passed | Failed |", "|---|---|---|---|---|"]
        lines += [f"| `{a['clip_id']}` | {a['role']} | {a['question']} | {a['passed']} "
                  f"| {a['failed']} |" for a in report["attention_checks"].values()]
    rules = report["screening"]["rules"]
    lines += ["", "## Method", "",
              f"* Screening rules applied (see deviations below if any): attention_low ≤ {rules['attention_low_max']}, "
              f"attention_high ≥ {rules['attention_high_min']}, at most "
              f"{rules['max_attention_failures']} failed checks; zero variance on "
              f"`{rules['zero_variance_question']}` excludes; first complete session per rater "
              "code counts; incomplete sessions excluded.",
              f"* MOS = mean of all valid ratings of test clips. 95 % CI: "
              f"{report['ci_methods']['ci95_t']}; secondary: {report['ci_methods']['ci95_bootstrap']}.",
              "* PASS requires valid raters ≥ 20 AND MOS > 4.0 (exact comparison).", ""]
    for d in report["screening"]["deviations_from_preregistration"]:
        lines.append(f"* **Deviation:** {d}")
    for w in report["warnings"]:
        lines.append(f"* Warning: {w}")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="KPI-06 MOS analysis")
    parser.add_argument("--results", required=True, help="directory of result JSON files")
    parser.add_argument("--key", required=True, help="PRIVATE_key.json from make_playlists")
    parser.add_argument("--target", default=None, help="override the pre-registered target")
    parser.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples (0 = off)")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    parser.add_argument("--attention-low-max", type=int, default=None)
    parser.add_argument("--attention-high-min", type=int, default=None)
    parser.add_argument("--max-attention-failures", type=int, default=None)
    parser.add_argument("--json", help="write the JSON report here")
    parser.add_argument("--markdown", help="write the Markdown report here")
    args = parser.parse_args(argv)

    try:
        report = analyze(args.results, args.key, target=args.target, n_boot=args.bootstrap,
                         seed=args.seed, screening_overrides={
                             "attention_low_max": args.attention_low_max,
                             "attention_high_min": args.attention_high_min,
                             "max_attention_failures": args.max_attention_failures,
                         })
    except (AnalysisError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    md = to_markdown(report)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as fh:
            fh.write(md)
    print(md)
    if report["inputs"]["files_read"] == 0:
        print("error: no result files — KPI-06 not measured", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
