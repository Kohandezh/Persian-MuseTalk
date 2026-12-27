"""
Tests for the Persian dataset tooling (datasets/persian/).

CPU-only and fast: all media is synthetic and generated in pytest's tmp
dirs; no dataset or model weights are used. Tests that need ffmpeg or the
bundled OpenCV Haar cascades are skipped when those are unavailable.

The tools are standalone scripts (``datasets/`` is deliberately not a
package, so it can never shadow the Hugging Face ``datasets`` library and
``coverage.py`` never shadows the ``coverage`` package); they are loaded
here by file path under unique module names.
"""

import csv
import hashlib
import importlib.util
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PERSIAN = ROOT / "datasets" / "persian"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"persian_{name}", PERSIAN / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cov = _load("coverage")
prov = _load("validate_provenance")
qc = _load("qc")
split = _load("split")
dedup = _load("dedup")

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not on PATH")


# ============================================================ coverage / IPA

def test_affricates_are_single_segments():
    assert cov.parse_ipa("tʃɒj dʒɒ") == ["tʃ", "ɒ", "j", "dʒ", "ɒ"]
    # tie-bar spelling is accepted; "." splits a genuine t + ʃ sequence
    assert cov.parse_ipa("t͡ʃe") == ["tʃ", "e"]
    assert cov.parse_ipa("hæt.ʃ") == ["h", "æ", "t", "ʃ"]
    assert cov.to_visemes(["tʃ", "dʒ", "ʃ", "ʒ"]) == ["V4"] * 4


def test_ezafe_after_consonant_and_vowel():
    assert cov.parse_ipa("ketɒb-e xub") == ["k", "e", "t", "ɒ", "b", "e", "x", "u", "b"]
    assert cov.parse_ipa("xɒne-je mɒ") == ["x", "ɒ", "n", "e", "j", "e", "m", "ɒ"]
    # the hyphen keeps ezafe inside the word: 1:1 alignment with Persian words
    assert cov.ipa_words("hævɒ-je tɒze") == ["hævɒ-je", "tɒze"]


def test_glottal_stop_and_length_marks():
    segs = cov.parse_ipa("ʔæz moʔælːem")
    assert segs[0] == "ʔ" and segs.count("ʔ") == 2
    assert segs.count("l") == 1          # length mark ignored, not doubled
    assert cov.VISEME_OF["ʔ"] == "V5"


def test_diphthongs_are_vowel_plus_glide():
    assert cov.parse_ipa("kejk") == ["k", "e", "j", "k"]
    assert cov.to_visemes(cov.parse_ipa("kejk")) == ["V5", "V7", "V6", "V5"]
    assert cov.parse_ipa("mowkul") == ["m", "o", "w", "k", "u", "l"]
    assert cov.VISEME_OF["w"] == "V11"
    with pytest.raises(cov.IpaError):
        cov.parse_ipa("wæ")             # w only allowed in /ow/


def test_aliases_rejected_in_strict_mode_and_normalised_otherwise():
    with pytest.raises(cov.IpaError):
        cov.parse_ipa("gɒh", strict=True)         # ASCII g
    assert cov.parse_ipa("gɒh", strict=False) == ["ɡ", "ɒ", "h"]
    assert cov.parse_ipa("ɣæzɒ", strict=False)[0] == "q"
    with pytest.raises(cov.IpaError):
        cov.parse_ipa("yek")                        # y is not Persian /j/


def test_pause_marker_is_silence_and_not_a_word():
    assert cov.parse_ipa("ʔin | ʔɒn") == ["ʔ", "i", "n", "sil", "ʔ", "ɒ", "n"]
    assert cov.ipa_words("ʔin | ʔɒn") == ["ʔin", "ʔɒn"]


def test_shipped_script_is_clean_and_meets_thresholds(capsys):
    rows = cov.load_script(cov.DEFAULT_SCRIPT)
    assert len(rows) >= 60
    assert cov.lint_script(rows) == []
    report = cov.compute_coverage(rows)
    assert cov.check_thresholds(report) == []
    assert all(report.phonemes[c] >= 5 for c in cov.CONSONANTS)
    assert all(report.phonemes[v] >= 10 for v in cov.VOWELS)
    assert all(report.visemes[f"V{i}"] >= 10 for i in range(1, 12))
    assert cov.main([]) == 0
    assert "PASS" in capsys.readouterr().out


def test_script_header_marks_draft():
    first = cov.DEFAULT_SCRIPT.read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith("#") and "DRAFT" in first and "review" in first


def _write_script(path, rows):
    lines = ["sentence_id\ttext_fa\tipa\tnotes"]
    lines += ["\t".join([r.sentence_id, r.text_fa, r.ipa, r.notes]) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_truncated_script_fails_coverage(tmp_path):
    rows = cov.load_script(cov.DEFAULT_SCRIPT)[:8]
    script = tmp_path / "short.tsv"
    _write_script(script, rows)
    failures = cov.check_thresholds(cov.compute_coverage(rows))
    assert any("ʒ" in f for f in failures)
    assert cov.main(["--script", str(script), "--min-sentences", "1"]) == 1
    # with the default minimum of 60 sentences it is a lint error (exit 2)
    assert cov.main(["--script", str(script)]) == 2


def test_lint_catches_misaligned_and_bad_rows():
    good = cov.load_script(cov.DEFAULT_SCRIPT)[0]
    dropped = cov.ScriptRow(2, "fa900", good.text_fa, good.ipa.rsplit(" ", 1)[0], "")
    dup = cov.ScriptRow(3, good.sentence_id, good.text_fa, good.ipa, "")
    short = cov.ScriptRow(4, "fa901", "سلام دوست من", "sælɒm dust-e mæn", "")
    problems = cov.lint_script([good, dropped, dup, short])
    text = "\n".join(problems)
    assert "IPA words vs" in text
    assert "duplicate sentence_id" in text
    assert "3 words" in text


# ============================================================== provenance

PROV_HEADER = list(prov.REQUIRED_COLUMNS) + list(prov.OPTIONAL_COLUMNS)


def _prov_row(i, raw_sha, proc_sha, **over):
    row = {
        "clip_id": f"SPK{1000 + i // 2}_S01_{i:04d}", "speaker_id": f"SPK{1000 + i // 2}",
        "session_id": "S01", "source_type": "studio", "licence": "project-consent-v0",
        "consent_form_id": f"CF-{1000 + i // 2}", "consent_train": "yes",
        "consent_eval": "yes", "consent_publish_subset": "no",
        "consent_commercial": "no", "in_public_subset": "no",
        "recorded_at": "2026-05-01T10:00:00+03:30", "raw_path": "", "raw_sha256": raw_sha,
        "processed_path": "", "processed_sha256": proc_sha, "notes": "",
    }
    row.update(over)
    return row


@pytest.fixture
def prov_setup(tmp_path):
    raw = tmp_path / "raw.mov"
    proc = tmp_path / "clip.mp4"
    raw.write_bytes(b"raw-bytes")
    proc.write_bytes(b"processed-bytes")
    raw_sha = hashlib.sha256(b"raw-bytes").hexdigest()
    proc_sha = hashlib.sha256(b"processed-bytes").hexdigest()
    rows = [_prov_row(0, raw_sha, proc_sha, raw_path="raw.mov", processed_path="clip.mp4"),
            _prov_row(1, raw_sha, proc_sha)]
    return tmp_path, rows


def _validate(tmp_path, rows, **kw):
    return prov.validate_rows(PROV_HEADER, rows, root=tmp_path, **kw)


def _messages(report):
    return " | ".join(i.message for i in report.errors)


def test_provenance_valid_rows_pass_with_hash_check(prov_setup):
    tmp_path, rows = prov_setup
    report = _validate(tmp_path, rows)
    assert report.ok, _messages(report)


def test_provenance_missing_consent(prov_setup):
    tmp_path, rows = prov_setup
    rows[1]["consent_form_id"] = ""
    assert "consent" in _messages(_validate(tmp_path, rows))
    rows[1]["consent_form_id"] = "CF-1000"
    rows[1]["consent_train"] = rows[1]["consent_eval"] = "no"
    assert "neither training nor evaluation" in _messages(_validate(tmp_path, rows))


def test_provenance_bad_enum_values(prov_setup):
    tmp_path, rows = prov_setup
    rows[0]["source_type"] = "youtube"
    rows[1]["consent_train"] = "maybe"
    msgs = _messages(_validate(tmp_path, rows))
    assert "source_type" in msgs and "consent_train='maybe'" in msgs


def test_provenance_duplicate_clip_id(prov_setup):
    tmp_path, rows = prov_setup
    rows[1]["clip_id"] = rows[0]["clip_id"]
    assert "duplicate clip_id" in _messages(_validate(tmp_path, rows))


def test_provenance_publish_without_consent(prov_setup):
    tmp_path, rows = prov_setup
    rows[0]["in_public_subset"] = "yes"
    assert "public subset without publish consent" in _messages(_validate(tmp_path, rows))
    for r in rows:   # same consent form -> same flags on every row
        r["consent_publish_subset"] = "yes"
    assert _validate(tmp_path, rows).ok


def test_provenance_hash_mismatch_and_missing_file(prov_setup):
    tmp_path, rows = prov_setup
    (tmp_path / "clip.mp4").write_bytes(b"tampered")
    assert "processed_sha256 mismatch" in _messages(_validate(tmp_path, rows))
    rows[0]["raw_path"] = "gone.mov"
    assert "not found" in _messages(_validate(tmp_path, rows))


def test_provenance_pseudonym_withdrawal_and_split_consent(prov_setup):
    tmp_path, rows = prov_setup
    rows[0]["speaker_id"] = "jane.doe@example.com"
    assert "pseudonymous" in _messages(_validate(tmp_path, rows))
    rows[0]["speaker_id"] = "SPK1000"
    assert "withdrawal" in _messages(_validate(tmp_path, rows, withdrawn=["SPK1000"]))
    for r in rows:
        r["consent_eval"] = "no"
    report = _validate(tmp_path, rows, split_lists={"test": [rows[0]["clip_id"]],
                                                    "train": ["UNKNOWN_CLIP"]})
    msgs = _messages(report)
    assert "without consent_eval" in msgs and "no provenance row" in msgs


def test_provenance_cli_and_shipped_schema(tmp_path, prov_setup):
    schema = PERSIAN / "provenance_schema.csv"
    header, rows = prov.read_rows(schema)
    assert set(header) == set(PROV_HEADER)
    assert len(rows) == 2 and all("EXAMPLE" in r["notes"] for r in rows)
    assert prov.main([str(schema)]) == 0
    tmp, good_rows = prov_setup
    assert prov.main([str(schema), "--split-dir", str(tmp / "no_lists")]) == 2
    good_rows[1]["clip_id"] = good_rows[0]["clip_id"]
    bad = tmp / "prov.csv"
    with open(bad, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PROV_HEADER)
        w.writeheader()
        w.writerows(good_rows)
    assert prov.main([str(bad), "--json", str(tmp / "r.json")]) == 1
    assert json.loads((tmp / "r.json").read_text())["ok"] is False


# ====================================================================== QC

SR = 16000


def _tone_with_pauses(noise_sigma, speech_fraction=0.6, seconds=10.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    gate = ((t % 1.0) < speech_fraction).astype(np.float64)  # 600 ms on / 400 ms off
    tone = 0.5 * np.sin(2 * np.pi * 220 * t) * gate
    return (tone + rng.normal(0, noise_sigma, t.size)).astype(np.float32)


def test_frame_energy_of_sine():
    t = np.arange(SR) / SR
    e = qc.frame_energies_db(0.5 * np.sin(2 * np.pi * 440 * t), SR)
    assert np.median(e) == pytest.approx(20 * np.log10(0.5 / np.sqrt(2)), abs=0.1)


def test_snr_estimate_on_tone_plus_noise():
    x = _tone_with_pauses(noise_sigma=0.005)
    snr = qc.estimate_snr_db(qc.frame_energies_db(x, SR))
    expected = 20 * np.log10((0.5 / np.sqrt(2)) / 0.005)        # ~37 dB
    assert snr == pytest.approx(expected, abs=1.5)
    noisy = qc.estimate_snr_db(qc.frame_energies_db(_tone_with_pauses(0.05), SR))
    assert noisy < 30 < snr
    only_noise = np.random.default_rng(1).normal(0, 0.01, 5 * SR)
    assert qc.estimate_snr_db(qc.frame_energies_db(only_noise, SR)) < 3


def test_silence_and_clipping_ratios():
    e = qc.frame_energies_db(_tone_with_pauses(0.005, speech_fraction=0.6), SR)
    assert qc.silence_ratio(e) == pytest.approx(0.4, abs=0.04)
    e_digital = qc.frame_energies_db(_tone_with_pauses(0.0, speech_fraction=0.25), SR)
    assert qc.silence_ratio(e_digital) == pytest.approx(0.75, abs=0.04)
    x = np.clip(2.0 * _tone_with_pauses(0.0), -1, 1)
    assert qc.clipping_ratio(x) > 0.01
    assert qc.clipping_ratio(_tone_with_pauses(0.0)) == 0.0


def test_face_metric_functions():
    one = [(10, 10, 220, 220)]
    dets = [one, one, one, [], [(0, 0, 50, 50), (100, 0, 60, 60)]]
    assert qc.single_face_ratio(dets) == pytest.approx(0.6)
    assert qc.frontal_ratio(dets) == pytest.approx(0.8)
    assert qc.median_face_height(dets) == 220
    assert qc.median_face_height([[], []]) is None
    assert qc.single_face_ratio([]) == 0.0


def _synthetic_face(h=480, w=640, face_h=260, dx=0):
    """Grey cartoon face (eyes, brows, nose, mouth) that the Haar cascade fires on."""
    import cv2
    img = np.full((h, w), 60, np.uint8)
    cx, cy, fw = w // 2 + dx, h // 2, int(face_h * 0.78)
    cv2.ellipse(img, (cx, cy), (fw // 2, face_h // 2), 0, 0, 360, 190, -1)
    ey, ex = cy - int(face_h * 0.12), int(fw * 0.22)
    for s in (-1, 1):
        cv2.ellipse(img, (cx + s * ex, ey - int(face_h * 0.08)),
                    (int(fw * 0.14), int(face_h * 0.025)), 0, 0, 360, 70, -1)
        cv2.ellipse(img, (cx + s * ex, ey), (int(fw * 0.11), int(face_h * 0.045)),
                    0, 0, 360, 40, -1)
    cv2.rectangle(img, (cx - int(fw * 0.04), ey), (cx + int(fw * 0.04), cy + int(face_h * 0.12)),
                  210, -1)
    cv2.ellipse(img, (cx, cy + int(face_h * 0.13)), (int(fw * 0.09), int(face_h * 0.03)),
                0, 0, 360, 120, -1)
    cv2.ellipse(img, (cx, cy + int(face_h * 0.27)), (int(fw * 0.2), int(face_h * 0.045)),
                0, 0, 360, 80, -1)
    img = cv2.GaussianBlur(img, (0, 0), 6)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="module")
def cascade():
    c = qc.load_cascade()
    if c is None:
        pytest.skip("OpenCV Haar cascades not available")
    return c


def test_haar_face_gates_on_synthetic_frames(cascade):
    th = qc.Thresholds()
    good = [_synthetic_face(dx=dx) for dx in (-40, 0, 40)]
    dets = qc.detect_faces(good, cascade)
    assert qc.single_face_ratio(dets) == 1.0
    assert qc.frontal_ratio(dets) == 1.0
    assert qc.median_face_height(dets) >= th.min_face_height
    small = qc.detect_faces([_synthetic_face(face_h=150)] * 2, cascade)
    assert qc.median_face_height(small) < th.min_face_height
    blank = qc.detect_faces([np.full((480, 640, 3), 128, np.uint8)] * 2, cascade)
    assert qc.frontal_ratio(blank) == 0.0 and qc.median_face_height(blank) is None
    two = np.concatenate([_synthetic_face(), _synthetic_face()], axis=1)
    pair = qc.detect_faces([two], cascade)
    assert qc.single_face_ratio(pair) == 0.0 and qc.frontal_ratio(pair) == 1.0


def test_parse_ffprobe_and_gates():
    info = {"format": {"duration": "12.0"},
            "streams": [{"codec_type": "video", "codec_name": "h264", "width": 1920,
                         "height": 1080, "avg_frame_rate": "25/1", "r_frame_rate": "25/1",
                         "nb_frames": "300"},
                        {"codec_type": "audio", "sample_rate": "48000", "channels": 2}]}
    p = qc.parse_ffprobe(info)
    assert (p.fps_avg, p.fps_nominal, p.width, p.audio_sr, p.nb_frames) == (25.0, 25.0, 1920, 48000, 300)
    m = {"fps_avg": 25.0, "fps_nominal": 25.0, "width": 1920, "height": 1080,
         "duration_s": 12.0, "audio_sr": 48000, "audio_channels": 2, "snr_db": 38.0,
         "silence_ratio": 0.2, "clipping_ratio": 0.0, "single_face_ratio": 1.0,
         "median_face_height_px": 320.0, "frontal_ratio": 1.0}
    gates, reasons = qc.evaluate_gates(m, qc.Thresholds())
    assert reasons == [] and gates["sync"] is None
    assert all(v for k, v in gates.items() if k != "sync")
    bad = dict(m, fps_avg=29.97, fps_nominal=30000 / 1001, duration_s=4.0,
               median_face_height_px=150.0)
    gates, reasons = qc.evaluate_gates(bad, qc.Thresholds())
    assert not gates["fps"] and not gates["duration"] and not gates["face_height"]
    assert len(reasons) == 3
    vfr = dict(m, fps_nominal=50.0)       # variable frame rate: nominal != average
    assert qc.evaluate_gates(vfr, qc.Thresholds())[0]["fps"] is False


def _write_wav(path, x, sr=SR):
    import soundfile as sf
    sf.write(str(path), x, sr, subtype="PCM_16")


@needs_ffmpeg
def test_qc_end_to_end_on_synthetic_clip(tmp_path):
    import cv2
    face = tmp_path / "face.png"
    cv2.imwrite(str(face), _synthetic_face(h=480, w=640, face_h=260))
    wav = tmp_path / "a.wav"
    _write_wav(wav, _tone_with_pauses(0.002, seconds=7.0))
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "25",
                    "-i", str(face), "-i", str(wav), "-t", "7", "-r", "25",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)], check=True)
    th = qc.Thresholds(min_short_side=480)
    rows, summary = qc.run_qc([str(clip)], th, n_frames=4)
    r = rows[0]
    assert r["passed"], r["reasons"]
    assert r["gate_sync"] == "skipped" and summary["sync_gate"].startswith("skipped")
    assert r["snr_db"] > 30 and 0.3 < r["silence_ratio"] < 0.5
    if summary["face_gate"] == "run":
        assert r["single_face_ratio"] == 1.0 and r["median_face_height_px"] >= 200
    # default thresholds: 640x480 is below the 1080p protocol minimum
    out = tmp_path / "qc.csv"
    assert qc.main(["--clips", str(clip), "--out-csv", str(out),
                    "--summary-json", str(tmp_path / "s.json"), "--fail-on-reject"]) == 1
    with open(out, encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    assert row["gate_resolution"] == "fail" and row["gate_sync"] == "skipped"


# =================================================================== split

def _manifest(n_speakers=80, female_share=0.6, seed=7):
    rng = random.Random(seed)
    rows = []
    for s in range(n_speakers):
        gender = "female" if s < int(n_speakers * female_share) else "male"
        accent = ("tehrani", "isfahani", "azeri", "khorasani")[s % 4]
        for c in range(3):
            rows.append({"clip_id": f"SPK{s:04d}_S01_{c:04d}", "speaker_id": f"SPK{s:04d}",
                         "gender": gender, "accent": accent,
                         "duration_s": str(rng.uniform(100, 200))})
    return rows


def test_split_invariants_and_targets():
    speakers = split.build_speakers(_manifest())
    parts = split.split_speakers(speakers, seed=1, test_min_speakers=20, test_min_hours=2.0,
                                 val_min_speakers=5, val_min_hours=0.2)
    ids = {k: {s.speaker_id for s in v} for k, v in parts.items()}
    assert not ids["train"] & ids["val"] and not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
    assert ids["train"] | ids["val"] | ids["test"] == set(speakers)
    test_hours = sum(s.seconds for s in parts["test"]) / 3600
    assert len(parts["test"]) >= 20 and test_hours >= 2.0
    assert len(parts["val"]) >= 5


def test_split_is_stratified_by_gender():
    speakers = split.build_speakers(_manifest(n_speakers=100, female_share=0.7))
    parts = split.split_speakers(speakers, seed=3, test_min_speakers=20, test_min_hours=0)
    n_test = len(parts["test"])
    females = sum(s.gender == "female" for s in parts["test"])
    assert abs(females - 0.7 * n_test) <= 1
    parts_acc = split.split_speakers(speakers, seed=3, test_min_speakers=20,
                                     test_min_hours=0, stratify_accent=True)
    accents = {s.accent for s in parts_acc["test"]}
    assert accents == {"tehrani", "isfahani", "azeri", "khorasani"}


def _write_manifest(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_split_cli_is_deterministic_and_writes_hashed_lists(tmp_path):
    rows = _manifest()
    shuffled = rows[:]
    random.Random(0).shuffle(shuffled)
    _write_manifest(tmp_path / "a.csv", rows)
    _write_manifest(tmp_path / "b.csv", shuffled)
    common = ["--seed", "42", "--min-train-speakers", "40", "--min-train-hours", "1",
              "--val-min-hours", "0.2"]
    assert split.main([str(tmp_path / "a.csv"), "--out-dir", str(tmp_path / "A")] + common) == 0
    assert split.main([str(tmp_path / "b.csv"), "--out-dir", str(tmp_path / "B")] + common) == 0
    for name in ("train", "val", "test"):
        a = (tmp_path / "A" / f"{name}.txt").read_bytes()
        assert a == (tmp_path / "B" / f"{name}.txt").read_bytes()   # order-independent
        lines = a.decode().splitlines()
        assert lines[0].startswith("#")          # MuseTalk skips the first line
        assert all(l.endswith(".json") for l in lines[1:])
        man = json.loads((tmp_path / "A" / "split_manifest.json").read_text())
        assert man["splits"][name]["list_sha256"] == hashlib.sha256(a).hexdigest()
    assert split.main([str(tmp_path / "a.csv"), "--out-dir", str(tmp_path / "C"),
                       "--seed", "43"] + common[2:]) == 0
    assert (tmp_path / "C" / "test.txt").read_bytes() != (tmp_path / "A" / "test.txt").read_bytes()


def test_split_errors():
    with pytest.raises(split.SplitError):      # not enough speakers for the test target
        split.split_speakers(split.build_speakers(_manifest(n_speakers=10)), seed=0)
    rows = _manifest(n_speakers=4)
    rows[1]["gender"] = "male"                 # SPK0000 now has two genders
    with pytest.raises(split.SplitError):
        split.build_speakers(rows)
    a = split.Speaker("SPK0001", "female", "x", ["c1"], 10)
    with pytest.raises(split.SplitError):
        split.assert_speaker_disjoint({"train": [a], "val": [], "test": [a]})
    rows = _manifest(n_speakers=4)
    for r in rows[:3]:
        r["qc_passed"] = "no"
    for r in rows[3:]:
        r["qc_passed"] = "yes"
    assert "SPK0000" not in split.build_speakers(rows)


# =================================================================== dedup

def test_average_hash_and_ncc_primitives():
    rng = np.random.default_rng(0)
    img = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    noisy = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    assert dedup.hamming(dedup.average_hash(img), dedup.average_hash(noisy)) <= 4
    assert dedup.hamming(dedup.average_hash(img), dedup.average_hash(255 - img)) >= 60
    a = rng.normal(size=1000).cumsum()
    ncc, lag = dedup.envelope_ncc(a, a[30:830] * 2 + 5, max_lag=100, min_overlap=400)
    assert ncc == pytest.approx(1.0) and lag == 30


def _make_clip(path, pattern, seed, seconds=3.0, size=96):
    """Tiny synthetic clip: moving gradient video + tone bursts audio."""
    rng = np.random.default_rng(seed)
    n = int(seconds * 25)
    ramp = np.linspace(0, 255, size)
    frames = []
    for i in range(n):
        base = np.tile(ramp, (size, 1)) if pattern == "horizontal" else np.tile(ramp[:, None], (1, size))
        img = np.clip(base + 20 * np.sin(i / 5.0), 0, 255).astype(np.uint8)
        frames.append(np.repeat(img[:, :, None], 3, axis=2))
    t = np.arange(int(seconds * SR)) / SR
    seg = SR // 10                                   # 100 ms segments
    amps = rng.uniform(0.05, 0.6, t.size // seg + 1)
    amps[rng.random(amps.size) < 0.3] = 0.0          # ~30 % pauses
    bursts = amps.repeat(seg)[: t.size]
    audio = (bursts * np.sin(2 * np.pi * 300 * t) + rng.normal(0, 0.003, t.size)).astype(np.float32)
    wav = path.with_suffix(".wav")
    _write_wav(wav, audio)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{size}x{size}", "-r", "25", "-i", "-", "-i", str(wav),
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
                   input=b"".join(f.tobytes() for f in frames), check=True)
    return path


@needs_ffmpeg
def test_dedup_finds_exact_and_reencoded_copies(tmp_path):
    a = _make_clip(tmp_path / "a.mp4", "horizontal", seed=1)
    b = _make_clip(tmp_path / "b.mp4", "vertical", seed=2)
    exact = tmp_path / "a_copy.mp4"
    shutil.copy(a, exact)
    near = tmp_path / "a_reencoded.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(a), "-vf", "scale=80:80",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "35",
                    "-c:a", "aac", "-b:a", "48k", str(near)], check=True)
    assert dedup.sha256_file(str(near)) != dedup.sha256_file(str(a))
    assert dedup.exact_duplicate_groups([str(a), str(b), str(exact), str(near)]) == \
        [sorted([str(a), str(exact)])]

    prints = [dedup.fingerprint(str(p)) for p in (a, b, exact, near)]
    pairs = {(Path(p.clip_a).name, Path(p.clip_b).name): p
             for p in dedup.find_duplicates(prints)}
    assert pairs[("a.mp4", "a_copy.mp4")].verdict == "exact"
    assert pairs[("a.mp4", "a_reencoded.mp4")].verdict == "near_duplicate"
    assert pairs[("a_copy.mp4", "a_reencoded.mp4")].verdict == "near_duplicate"
    assert not any("b.mp4" in k for k in pairs), pairs
    distinct = dedup.compare(prints[0], prints[1])
    assert distinct.verdict == "distinct" and distinct.video_distance > 6
    # same framing, different audio (like two takes in one session): only
    # reported on request
    take2 = dedup.fingerprint(str(_make_clip(tmp_path / "take2.mp4", "horizontal", seed=3)))
    assert dedup.compare(prints[0], take2).verdict == "video_only"
    assert dedup.find_duplicates([prints[0], take2]) == []
    assert len(dedup.find_duplicates([prints[0], take2], report_video_only=True)) == 1

    out = tmp_path / "dups.csv"
    assert dedup.main(["--clips", str(tmp_path / "*.mp4"), "--out-csv", str(out),
                       "--fail-on-duplicates"]) == 1
    with open(out, encoding="utf-8") as fh:
        assert {r["verdict"] for r in csv.DictReader(fh)} == {"exact", "near_duplicate"}
