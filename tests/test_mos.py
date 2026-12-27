"""
Tests for the KPI-06 MOS study kit (benchmarks/mos/).

Everything here is synthetic: clip lists, media files (a few bytes) and rater
results are generated in temp directories. No real MOS is measured.
"""

import json
import math
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from benchmarks.mos import analyze_mos as am
from benchmarks.mos import make_playlists as mp
from benchmarks.mos.make_playlists import Clip, StudyError, build_study

CONDITIONS = ("real", "baseline_musetalk15", "persian_finetuned")
TARGET = "persian_finetuned"
APP = Path(mp.__file__).with_name("rating_app.html")

# Student t 0.975 quantiles (standard tables / scipy).
T975 = {1: 12.706204736, 2: 4.302652730, 5: 2.570581836, 19: 2.093024054,
        23: 2.068657610, 100: 1.983971519, 1000: 1.962339081}


def make_clips(n_sent=12, n_spk=4, conditions=CONDITIONS, sentence=None):
    clips = []
    for cond in conditions:
        for s in range(n_sent):
            clips.append(Clip(
                clip_id=f"{cond}_s{s:02d}", condition=cond, src=f"src/{cond}/s{s:02d}.mp4",
                speaker_id=f"spk{s % n_spk}", sentence_id=sentence or f"sent{s:02d}"))
    clips += [
        Clip("attn_low_1", "attention", "src/attn/mismatch.mp4", "spkX", "sentX1",
             role="attention_low"),
        Clip("attn_high_1", "real", "src/attn/real_high.mp4", "spkY", "sentX2",
             role="attention_high"),
        Clip("train_1", "training", "src/train/t1.mp4", "spkZ", "sentT", role="training"),
    ]
    return clips


def study(n_raters=24, seed=7, **kw):
    kw.setdefault("target", TARGET)
    return build_study(make_clips(), n_raters, seed, **kw)


def roles_of(st, manifest):
    return [st.key["clips"][it["item_id"]]["role"] for it in manifest["items"]]


# ===================================================== make_playlists

def test_playlists_deterministic_with_seed():
    a, b = study(seed=123), study(seed=123)
    assert a.manifests == b.manifests
    assert a.key == b.key
    c = study(seed=124)
    assert [m["items"] for m in a.manifests] != [m["items"] for m in c.manifests]
    # different raters get different orders
    assert len({tuple(i["item_id"] for i in m["items"]) for m in a.manifests}) == len(a.manifests)


def test_full_design_each_rater_sees_every_clip_once():
    st = study()
    tests = {oid for oid, c in st.key["clips"].items() if c["role"] == "test"}
    for m in st.manifests:
        ids = [it["item_id"] for it in m["items"]]
        assert len(ids) == len(set(ids))
        assert {i for i in ids if i in tests} == tests
        conds = Counter(st.key["clips"][i]["condition"] for i in ids if i in tests)
        assert conds == {c: 12 for c in CONDITIONS}


def test_subset_design_is_balanced_across_raters():
    st = study(n_raters=24, per_condition=5)
    coverage = Counter()
    for m in st.manifests:
        test_ids = [it["item_id"] for it in m["items"]
                    if st.key["clips"][it["item_id"]]["role"] == "test"]
        per_cond = Counter(st.key["clips"][i]["condition"] for i in test_ids)
        assert per_cond == {c: 5 for c in CONDITIONS}
        coverage.update(test_ids)
    for cond in CONDITIONS:
        counts = [coverage[oid] for oid, c in st.key["clips"].items()
                  if c["role"] == "test" and c["condition"] == cond]
        assert len(counts) == 12 and max(counts) - min(counts) <= 1  # 24*5/12 = 10 each
        assert min(counts) == 10


def test_no_same_sentence_back_to_back():
    for seed in range(5):
        st = study(seed=seed)
        for m in st.manifests:
            sents = [st.key["clips"][it["item_id"]]["sentence_id"] for it in m["items"]]
            assert all(x != y for x, y in zip(sents, sents[1:]))


def test_attention_checks_inserted_spread_and_not_first():
    st = study()
    for m in st.manifests:
        roles = roles_of(st, m)
        pos = [i for i, r in enumerate(roles) if r in mp.ATTENTION_ROLES]
        assert sorted(roles[i] for i in pos) == ["attention_high", "attention_low"]
        assert min(pos) >= 2
        half = len(roles) / 2
        assert pos[0] < half <= pos[1]
        assert len(m["training"]) == 1
        assert st.key["clips"][m["training"][0]["item_id"]]["role"] == "training"
        assert "training" not in roles


def test_constrained_shuffle_never_violates_and_detects_infeasible():
    import random
    items = list("aaabbbcc")
    for s in range(50):
        out = mp.constrained_shuffle(items, key=lambda x: x, rng=random.Random(s))
        assert sorted(out) == sorted(items)
        assert all(x != y for x, y in zip(out, out[1:]))
    with pytest.raises(StudyError):
        mp.constrained_shuffle(list("aaab"), key=lambda x: x, rng=random.Random(0))


def test_infeasible_sentence_design_rejected():
    with pytest.raises(StudyError):
        build_study(make_clips(n_sent=3, conditions=("persian_finetuned",), sentence="same"),
                    2, 1, target=TARGET)


def test_validation_requires_training_attention_and_target():
    clips = [c for c in make_clips() if c.role != "attention_low"]
    with pytest.raises(StudyError, match="attention_low"):
        build_study(clips, 2, 1, target=TARGET)
    clips = [c for c in make_clips() if c.role != "training"]
    with pytest.raises(StudyError, match="training"):
        build_study(clips, 2, 1, target=TARGET)
    with pytest.raises(StudyError, match="target"):
        build_study(make_clips(), 2, 1, target="nope")


def test_manifests_contain_no_key_information():
    st = study()
    secret_terms = set(CONDITIONS) | {"attention", "training", "mismatch", "src/"}
    secret_terms |= {c["clip_id"] for c in st.key["clips"].values()}
    secret_terms |= {c["speaker_id"] for c in st.key["clips"].values()}
    secret_terms |= {c["sentence_id"] for c in st.key["clips"].values()}
    for m in st.manifests:
        assert set(m) == {"format", "study_id", "manifest_id", "rater_code", "questions",
                          "primary_question", "break_every", "training", "items"}
        for it in m["items"] + m["training"]:
            assert set(it) == {"item_id", "src"}
            assert re.fullmatch(r"media/[0-9a-f]{12}\.mp4", it["src"])
        text = json.dumps(m["items"] + m["training"]) + m["rater_code"] + m["manifest_id"]
        for term in secret_terms:
            assert term not in text, term


def _materialise(tmp_path, clips):
    for c in clips:
        p = tmp_path / c.src
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\x00fake-mp4\x00")


def test_write_study_keeps_key_outside_bundle(tmp_path):
    clips = make_clips()
    _materialise(tmp_path, clips)
    st = build_study(clips, 4, 99, target=TARGET)
    out = tmp_path / "study"
    paths = mp.write_study(st, str(out), clips_base_dir=str(tmp_path))
    bundle, key = Path(paths["bundle"]), Path(paths["key"])
    assert key.is_file() and not mp._is_within(key, bundle)
    assert json.loads(key.read_text(encoding="utf-8"))["format"] == mp.FORMAT_KEY
    shipped = [p for p in bundle.rglob("*") if p.is_file()]
    assert len([p for p in shipped if p.parent.name == "manifests"]) == 4
    assert len([p for p in shipped if p.parent.name == "media"]) == len(clips)
    assert (bundle / "index.html").read_bytes() == APP.read_bytes()
    for p in shipped:
        assert "key" not in p.name.lower() and "private" not in p.name.lower()
        text = p.read_bytes().decode("utf-8", "ignore")
        assert mp.FORMAT_KEY not in text
        for cond in CONDITIONS:
            assert cond not in text and cond not in p.name
    # Refuse a key inside the bundle, and refuse to overwrite an existing key.
    with pytest.raises(StudyError, match="inside"):
        mp.write_study(st, str(out), key_path=str(bundle / "k.json"),
                       clips_base_dir=str(tmp_path), force=True)
    with pytest.raises(StudyError, match="already exists"):
        mp.write_study(st, str(out), clips_base_dir=str(tmp_path))


def test_reference_mode_blinding_check():
    with pytest.raises(StudyError, match="Blinding"):
        study(media_mode="reference")
    st = study(media_mode="reference", allow_revealing_paths=True)
    assert any(w.startswith("blinding:") for w in st.warnings)


def test_mixed_file_types_fail_blinding():
    clips = make_clips()
    clips[0] = Clip(clips[0].clip_id, clips[0].condition, "src/x/a.mov",
                    clips[0].speaker_id, clips[0].sentence_id)
    with pytest.raises(StudyError, match="file types"):
        build_study(clips, 2, 1, target=TARGET)


def test_load_clips_csv_and_cli(tmp_path):
    clips = make_clips(n_sent=4)
    _materialise(tmp_path, clips)
    rows = ["clip_id,condition,path,speaker_id,sentence_id,role"]
    rows += [f"{c.clip_id},{c.condition},{c.src},{c.speaker_id},{c.sentence_id},{c.role}"
             for c in clips]
    csv_path = tmp_path / "clips.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    loaded = mp.load_clips(str(csv_path))
    assert [c.clip_id for c in loaded] == [c.clip_id for c in clips]
    assert loaded[-1].role == "training" and loaded[0].role == "test"
    rc = mp.main(["--clips", str(csv_path), "--out", str(tmp_path / "s"), "--raters", "3",
                  "--seed", "5"])
    assert rc == 0
    assert (tmp_path / "s" / "PRIVATE_key.json").is_file()
    assert len(list((tmp_path / "s" / "rater_bundle" / "manifests").glob("*.json"))) == 3
    assert (tmp_path / "s" / "rater_codes.csv").read_text().count("\n") == 4


# ===================================================== analyze_mos

LOW_OK = {"overall": 1, "lipsync": 1, "visual": 3}
HIGH_OK = {"overall": 5, "lipsync": 5, "visual": 5}


def default_rating(r, meta):
    """Target: rater-level means alternate 4/5 (MOS 4.5); real 5/4; baseline 3/2."""
    cond, s = meta["condition"], int(meta["sentence_id"][-2:])
    if cond == TARGET:
        v = 4 if r % 2 == 0 else 5
    elif cond == "real":
        v = 5 if s % 3 else 4
    else:
        v = 3 if s % 2 else 2
    return {"overall": v, "lipsync": v, "visual": v}


def make_result(st, m, rate, *, completed=True, session_id=None,
                started="2026-11-01T10:00:00Z", attention=(LOW_OK, HIGH_OK), drop_last=0):
    r = int(m["rater_code"][1:3]) - 1
    items = []
    for pos, it in enumerate(m["items"], 1):
        meta = st.key["clips"][it["item_id"]]
        if meta["role"] == "attention_low":
            ratings = dict(attention[0])
        elif meta["role"] == "attention_high":
            ratings = dict(attention[1])
        else:
            ratings = rate(r, meta)
        items.append({"item_id": it["item_id"], "position": pos, "ratings": ratings,
                      "comment": "", "play_count": 1, "played_to_end": True})
    for it in items[len(items) - drop_last:]:
        it["ratings"] = {}
    return {
        "format": mp.FORMAT_RESULT, "app_version": "test", "study_id": st.key["study_id"],
        "manifest_id": m["manifest_id"], "rater_code": m["rater_code"],
        "session_id": session_id or f"s-{m['manifest_id']}", "started_at": started,
        "updated_at": started, "finished_at": started if completed else None,
        "completed": completed, "training": [], "items": items,
        "environment": {"user_agent": "pytest"},
    }


def run_analysis(tmp_path, st, results, **kw):
    key = tmp_path / "PRIVATE_key.json"
    key.write_text(json.dumps(st.key), encoding="utf-8")
    rdir = tmp_path / "results"
    rdir.mkdir(exist_ok=True)
    for i, res in enumerate(results):
        (rdir / f"r{i:03d}.json").write_text(json.dumps(res), encoding="utf-8")
    return am.analyze(str(rdir), str(key), **kw)


def test_t_quantile_fallback_matches_tables():
    for df, t in T975.items():
        assert am._t_ppf_fallback(0.975, df) == pytest.approx(t, abs=1e-6)
        assert am.t_ppf(0.975, df) == pytest.approx(t, abs=1e-6)
    assert am._t_ppf_fallback(0.025, 10) == pytest.approx(-am._t_ppf_fallback(0.975, 10))


def test_known_means_give_expected_mos_and_ci(tmp_path):
    st = study(n_raters=24, seed=11)
    rep = run_analysis(tmp_path, st, [make_result(st, m, default_rating) for m in st.manifests])
    e = rep["conditions"][TARGET]["overall"]
    assert e["n_raters"] == 24 and e["n_clips"] == 12 and e["n_ratings"] == 24 * 12
    assert e["n_speakers"] == 4
    assert e["mos"] == pytest.approx(4.5) and e["rater_mean_mos"] == pytest.approx(4.5)
    sd_means = math.sqrt(24 * 0.25 / 23)
    half = T975[23] * sd_means / math.sqrt(24)
    assert e["sd_rater_means"] == pytest.approx(sd_means)
    assert e["ci95_t"] == pytest.approx([4.5 - half, 4.5 + half], abs=1e-6)
    assert e["df"] == 23
    lo, hi = e["ci95_bootstrap"]
    assert lo < 4.5 < hi and hi - lo < 1.0
    assert rep["conditions"]["baseline_musetalk15"]["overall"]["mos"] == pytest.approx(2.5)
    assert rep["verdict"]["status"] == "PASS"
    assert rep["verdict"]["valid_raters"] == 24
    assert rep["verdict"]["ci_lower_gt_threshold"] is True
    assert rep["sessions"]["excluded"] == []
    # attention items never enter condition statistics
    assert rep["conditions"]["real"]["overall"]["n_clips"] == 12
    md = am.to_markdown(rep)
    assert "**Verdict: PASS**" in md and "| `persian_finetuned` (target) | 4.50 |" in md


def test_exclusion_rules(tmp_path):
    st = study(n_raters=30, seed=3)
    ms = st.manifests
    results = [make_result(st, m, default_rating) for m in ms[:20]]
    # incomplete session (closed early, last 5 items unrated)
    results.append(make_result(st, ms[20], default_rating, completed=False, drop_last=5))
    # failed low attention check (mismatched audio rated 4 on lip-sync)
    results.append(make_result(st, ms[21], default_rating,
                               attention=({"overall": 4, "lipsync": 4, "visual": 4}, HIGH_OK)))
    # failed high attention check
    results.append(make_result(st, ms[22], default_rating,
                               attention=(LOW_OK, {"overall": 2, "lipsync": 2, "visual": 2})))
    # zero variance on the primary question
    flat = lambda r, meta: {"overall": 4, "lipsync": 3 + r % 2, "visual": 4}  # noqa: E731
    results.append(make_result(st, ms[23], flat))
    # duplicate rater code: second complete session of ms[0]'s code is excluded
    results.append(make_result(st, ms[0], default_rating, session_id="later",
                               started="2026-11-02T09:00:00Z"))
    # the same session exported twice (partial backup + final): collapsed, not excluded
    results.append(make_result(st, ms[1], default_rating, completed=False, drop_last=10))
    # rater code typed for another manifest
    bad = make_result(st, ms[24], default_rating)
    bad["rater_code"] = "R99-XXXX"
    results.append(bad)
    # unknown manifest
    unk = make_result(st, ms[25], default_rating)
    unk["manifest_id"] = "m_bogus"
    results.append(unk)
    rep = run_analysis(tmp_path, st, results)
    (tmp_path / "results" / "junk.json").write_text("{not json", encoding="utf-8")
    rep = am.analyze(str(tmp_path / "results"), str(tmp_path / "PRIVATE_key.json"))

    by_code = {e["rater_code"]: e["reasons"] for e in rep["sessions"]["excluded"]}
    assert by_code[ms[20]["rater_code"]] == ["incomplete"]
    assert by_code[ms[21]["rater_code"]] == ["failed_attention_check"]
    assert by_code[ms[22]["rater_code"]] == ["failed_attention_check"]
    assert by_code[ms[23]["rater_code"]] == ["zero_variance"]
    assert by_code["R99-XXXX"] == ["rater_code_mismatch"]
    assert by_code[ms[25]["rater_code"]] == ["unknown_manifest"]
    dup = [e for e in rep["sessions"]["excluded"] if "duplicate_rater_code" in e["reasons"]]
    assert len(dup) == 1 and dup[0]["rater_code"] == ms[0]["rater_code"]
    assert dup[0]["first_session_file"] == "r000.json"
    assert len(rep["sessions"]["superseded_exports"]) == 1
    assert rep["inputs"]["unreadable_files"][0]["file"] == "junk.json"
    counts = rep["exclusion_counts"]
    assert counts["incomplete"] == 1 and counts["failed_attention_check"] == 2
    assert counts["zero_variance"] == 1 and counts["duplicate_rater_code"] == 1
    assert rep["sessions"]["valid"] == 20
    assert rep["verdict"]["valid_raters"] == 20 and rep["verdict"]["status"] == "PASS"
    att = {a["role"]: a for a in rep["attention_checks"].values()}
    assert att["attention_low"]["failed"] == 1 and att["attention_high"]["failed"] == 1


def test_overriding_preregistered_rules_is_reported(tmp_path):
    st = study(n_raters=20, seed=3)
    results = [make_result(st, m, default_rating) for m in st.manifests]
    rep = run_analysis(tmp_path, st, results,
                       screening_overrides={"attention_low_max": 3})
    assert rep["screening"]["deviations_from_preregistration"]
    assert "Deviation" in am.to_markdown(rep)


@pytest.mark.parametrize("n_raters,expected", [(19, "INSUFFICIENT_RATERS"), (20, "PASS")])
def test_verdict_19_vs_20_raters(tmp_path, n_raters, expected):
    st = study(n_raters=n_raters, seed=5)
    rep = run_analysis(tmp_path, st, [make_result(st, m, default_rating) for m in st.manifests])
    assert rep["conditions"][TARGET]["overall"]["mos"] > 4.0
    assert rep["verdict"]["valid_raters"] == n_raters
    assert rep["verdict"]["status"] == expected


def test_mean_exactly_four_is_not_a_pass(tmp_path):
    def rate(r, meta):
        d = default_rating(r, meta)
        if meta["condition"] == TARGET:  # 3s and 5s in equal number -> exactly 4.0
            v = 3 if int(meta["sentence_id"][-2:]) % 2 else 5
            d = {"overall": v, "lipsync": v, "visual": v}
        return d
    st = study(n_raters=20, seed=8)
    rep = run_analysis(tmp_path, st, [make_result(st, m, rate) for m in st.manifests])
    assert rep["conditions"][TARGET]["overall"]["mos"] == 4.0
    assert rep["verdict"]["mos_gt_threshold"] is False
    assert rep["verdict"]["status"] == "FAIL"
    assert rep["verdict"]["ci_lower_gt_threshold"] is False


def test_kpi_verdict_logic_unit():
    def entry(n_raters, total, n):
        return {"n_raters": n_raters, "sum_ratings": total, "n_ratings": n,
                "mos": total / n, "ci95_t": [total / n - 0.1, total / n + 0.1]}
    assert am.kpi_verdict(entry(20, 401, 100), TARGET)["status"] == "PASS"
    assert am.kpi_verdict(entry(20, 400, 100), TARGET)["status"] == "FAIL"
    assert am.kpi_verdict(entry(19, 450, 100), TARGET)["status"] == "INSUFFICIENT_RATERS"
    assert am.kpi_verdict(entry(19, 300, 100), TARGET)["status"] == "INSUFFICIENT_RATERS"
    v = am.kpi_verdict(entry(25, 410, 100), TARGET)
    assert v["status"] == "PASS" and v["ci_lower_gt_threshold"] is False  # 4.1 - 0.1 = 4.0
    assert am.kpi_verdict(None, TARGET)["status"] == "NOT_MEASURED"


def test_missing_inputs_are_reported_not_fabricated(tmp_path):
    st = study(n_raters=4, seed=1)
    rep = run_analysis(tmp_path, st, [])
    assert rep["verdict"]["status"] == "NOT_MEASURED"
    assert rep["verdict"]["mos"] is None
    assert any("no result files" in w for w in rep["warnings"])
    assert am.main(["--results", str(tmp_path / "results"),
                    "--key", str(tmp_path / "PRIVATE_key.json")]) == 1
    assert am.main(["--results", str(tmp_path / "results"),
                    "--key", str(tmp_path / "missing.json")]) == 2
    assert am.main(["--results", str(tmp_path / "nope"),
                    "--key", str(tmp_path / "PRIVATE_key.json")]) == 2


def test_cli_writes_json_and_markdown(tmp_path):
    st = study(n_raters=20, seed=2)
    run_analysis(tmp_path, st, [make_result(st, m, default_rating) for m in st.manifests])
    out_json, out_md = tmp_path / "rep.json", tmp_path / "rep.md"
    rc = am.main(["--results", str(tmp_path / "results"), "--key",
                  str(tmp_path / "PRIVATE_key.json"), "--json", str(out_json),
                  "--markdown", str(out_md), "--bootstrap", "200"])
    assert rc == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["verdict"]["status"] == "PASS"
    assert out_md.read_text(encoding="utf-8").startswith("# KPI-06 MOS report")


def test_bootstrap_ci_properties():
    matrix = [[(r + c) % 5 + 1 for c in range(10)] for r in range(8)]
    a = am.bootstrap_ci(matrix, n_boot=500, seed=1)
    assert a == am.bootstrap_ci(matrix, n_boot=500, seed=1)
    mean = sum(map(sum, matrix)) / 80
    assert a[0] < mean < a[1]
    assert am.bootstrap_ci([[4, 5, 3]], n_boot=100) == (None, None)


# ===================================================== rating_app.html

def test_rating_app_is_self_contained():
    html = APP.read_text(encoding="utf-8")
    assert not re.search(r"https?://", html, re.I)
    assert not re.search(r"<script[^>]*\bsrc\s*=", html, re.I)
    assert not re.search(r"<link\b", html, re.I)
    style = "".join(re.findall(r"<style>(.*?)</style>", html, re.S))
    assert "@import" not in style and "url(" not in style
    assert not re.search(r"<(img|iframe|object|embed)\b", html, re.I)


def test_rating_app_rtl_persian_and_required_ui():
    html = APP.read_text(encoding="utf-8")
    assert re.search(r'<html[^>]*lang="fa"[^>]*dir="rtl"', html)
    for label in ("۵ عالی", "۴ خوب", "۳ متوسط", "۲ ضعیف", "۱ بد"):
        assert label in html, label
    assert '"Vazirmatn", "B Nazanin", Tahoma, sans-serif' in html
    for needle in ("'overall'", "'lipsync'", "'visual'",           # three questions
                   "localStorage", "try {",                         # guarded autosave
                   'type="file"', "fetch(",                         # both manifest paths
                   "'ended'", "MIN_COVERAGE",                       # play to end first
                   "play_count", "user_agent", "session_id",        # result fields
                   ":focus-visible", "max-width: 560px",            # a11y + phone width
                   mp.FORMAT_RESULT, mp.FORMAT_MANIFEST):
        assert needle in html, needle


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_rating_app_script_parses(tmp_path):
    html = APP.read_text(encoding="utf-8")
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert len(scripts) == 1
    js = tmp_path / "app.js"
    js.write_text(scripts[0], encoding="utf-8")
    proc = subprocess.run(["node", "--check", str(js)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
