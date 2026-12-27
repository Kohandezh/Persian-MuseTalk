# Persian audio-visual dataset tooling (MuseTalk 1.5 fine-tuning and evaluation)

**This folder includes tools and templates only.** The recording script and its IPA are a **draft that must be
reviewed by a native-speaker linguist** before the first session. The consent
form is a **draft that must be reviewed by a lawyer** (and an ethics committee
if one applies).

The project's quality KPIs (LSE-D, LSE-C, FID, SSIM, MOS; see
[`benchmarks/README.md`](../../benchmarks/README.md)) only mean something on a
**consented, speaker-independent Persian test set**. This folder holds the
tooling to build one.

| File | Purpose |
|---|---|
| [`recording_script_fa.tsv`](recording_script_fa.tsv) | 70 everyday Persian sentences with broad IPA (`sentence_id, text_fa, ipa, notes`). **Draft.** |
| [`coverage.py`](coverage.py) | Parses the IPA, counts phonemes and visemes, fails below the coverage thresholds |
| [`RECORDING_PROTOCOL_FA.md`](RECORDING_PROTOCOL_FA.md) | Studio, audio, session, diversity, naming, metadata rules and what is forbidden (Persian) |
| [`CONSENT_FORM_FA.md`](CONSENT_FORM_FA.md) | Consent-form draft (Persian), «پیش‌نویس — نیازمند بازبینی حقوقی» |
| [`provenance_schema.csv`](provenance_schema.csv) | Header of the per-clip provenance/consent register + 2 fake example rows |
| [`validate_provenance.py`](validate_provenance.py) | Validates the register (consent, enums, ids, hashes, publish consent, withdrawals) |
| [`qc.py`](qc.py) | Per-clip quality gates (format, audio, face, optional SyncNet) → CSV + JSON summary |
| [`dedup.py`](dedup.py) | Exact (SHA-256) and near-duplicate (frame aHash + audio envelope NCC) detection |
| [`split.py`](split.py) | Seeded, speaker-independent, gender-stratified train/val/test split → MuseTalk lists + SHA-256 manifest |

Tests: [`tests/test_dataset_tools.py`](../../tests/test_dataset_tools.py)
(synthetic media only, CPU, ~10 s):

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest tests/test_dataset_tools.py -q -p no:cacheprovider
```

Requirements: Python ≥ 3.9, `numpy`, `opencv-python(-headless)` (bundled Haar
cascades in `cv2.data`), `soundfile` (tests only), `ffmpeg`/`ffprobe` on
`PATH`. The scripts are standalone (run them by path). `datasets/` is
intentionally **not** a Python package so it never shadows the Hugging Face
`datasets` library, and `coverage.py` is never importable as `coverage`.

## Pipeline

```
record ──► provenance ──► convert/segment ──► QC ──► dedup ──► split ──► MuseTalk preprocess
(protocol,   (register +     (25 fps CFR,       (qc.py) (dedup.py) (split.py)  (landmarks/meta,
 consent)     validator)      ≤ 30 s clips)                                     train with our lists)
```

### 1. Record

Follow [`RECORDING_PROTOCOL_FA.md`](RECORDING_PROTOCOL_FA.md): ≥ 1080p, 25 fps
CFR (or 50 fps → `-r 25`), frontal framing, face ≥ 200 px tall in the 25 fps
video, even light, plain background, lavalier/condenser at ≥ 48 kHz, SNR
target ≥ 30 dB, no music. Read the script in takes of 3–5 sentences
(**> 7 s per take**, see MuseTalk notes below) plus 5–10 min free speech.
Every speaker signs [`CONSENT_FORM_FA.md`](CONSENT_FORM_FA.md) (after legal
review) and gets a pseudonymous id `SPK####`. Scraping YouTube, Aparat,
podcasts, TV, radio or social media without an explicit written licence for
ML training is forbidden.

Check the script before printing it:

```bash
python datasets/persian/coverage.py                 # exit 0 = thresholds met
python datasets/persian/coverage.py --json coverage.json
```

### 2. Provenance

One row per clip in `provenance.csv` with the columns of
[`provenance_schema.csv`](provenance_schema.csv) (delete the two `EXAMPLE`
rows). `raw_path`/`processed_path` are optional; when present the file's
SHA-256 is recomputed and compared.

```bash
python datasets/persian/validate_provenance.py provenance.csv --root /data/persian \
    --withdrawn withdrawn.txt --json provenance_report.json
```

### 3. Convert and segment (same commands as MuseTalk's `scripts/preprocess.py`)

```bash
ffmpeg -i raw/SPK0001_S01_T003_cam.mp4 -r 25 -crf 15 -c:v libx264 -pix_fmt yuv420p \
       -g 25 -sc_threshold 0 25fps/SPK0001_S01_T003.mp4   # key frame every 1 s, see notes
ffmpeg -i 25fps/SPK0001_S01_T003.mp4 -c copy -map 0 -segment_time 30 -f segment \
       -reset_timestamps 1 clips/SPK0001_S01_T003_C%03d.mp4
```

The clip file stem (`SPK0001_S01_T003_C000`) is the `clip_id` everywhere
(provenance, QC, split lists, MuseTalk meta JSON name). The last segment of a
take is the remainder; if it is shorter than 6.4 s QC rejects it (or re-cut
the take so the remainder is long enough).

### 4. QC

```bash
python datasets/persian/qc.py --clips 'clips/*.mp4' --out-csv qc.csv --summary-json qc_summary.json
# optional SyncNet AV-offset gate (needs a joonson/syncnet_python checkout + weights):
python datasets/persian/qc.py --clips 'clips/*.mp4' --out-csv qc.csv --syncnet-dir /opt/syncnet_python
```

Gates and defaults (all are CLI options; see the `qc.py` docstring):
25 ± 0.1 fps with average = nominal rate (CFR); short side ≥ 1080 px;
6.4–30.5 s; audio present, ≥ 16 kHz, ≤ 2 channels; SNR estimate ≥ 30 dB;
silence ratio ≤ 0.5; clipping ≤ 0.1 % of samples; on 16 sampled frames:
exactly one Haar face in ≥ 90 %, median face height ≥ 200 px, frontal face in
≥ 90 %; with SyncNet: |AV offset| ≤ 1 frame and LSE-C ≥ 3.0. Without
`--syncnet-dir` the sync gate is reported as `skipped` and does not fail
clips. QC never deletes anything; it writes `qc.csv` (one row per clip, a
`pass/fail/skipped` column per gate, `passed`, `reasons`) and the summary
(clips, passed, hours total/passed, failures per gate).

### 5. Dedup

```bash
python datasets/persian/dedup.py --clips 'clips/*.mp4' --out-csv dups.csv --summary-json dups.json
```

Verdicts: `exact` (same SHA-256), `near_duplicate` (frame aHash distance ≤ 6
of 64 bits **and** audio-envelope NCC ≥ 0.9: re-encodes/re-uploads of one
take), `audio_only` (same audio, different picture: review). `video_only`
pairs are normal inside one session (same framing and light) and are only
listed with `--report-video-only`. Keep one clip per duplicate group before
splitting; retakes of the same sentence in one session can legitimately be
flagged, keep the better take.

### 6. Split

Input: CSV of the QC-passed, de-duplicated, consented clips with
`clip_id, speaker_id, gender, duration_s[, accent][, qc_passed]`.

```bash
python datasets/persian/split.py clips_final.csv --out-dir lists --seed 20261014 \
    [--stratify-accent] [--test-min-speakers 20 --test-min-hours 2 \
     --val-min-speakers 5 --val-min-hours 0.5 --min-train-speakers 50 --min-train-hours 10]
python datasets/persian/validate_provenance.py provenance.csv --split-dir lists
```

Whole speakers go to one split; the test split is filled first, then val, the
rest is train. It exits non-zero if a target cannot be met or any speaker
would appear in two splits. Outputs `train.txt`, `val.txt`, `test.txt` and
`split_manifest.json` (seed, parameters, input SHA-256, per-split speakers,
hours, gender/accent counts, SHA-256 of each list). Freeze the test list and
cite its SHA-256 in every KPI report.

### 7. MuseTalk preprocess and training

Run MuseTalk 1.5's landmark/meta step (`analyze_video` in
`scripts/preprocess.py`, S3FD + DWPose; writes `<meta_root>/<clip_id>.json`
with `mp4_path`, `wav_path`, `face_list`, `landmark_list`) and extract 16 kHz
mono WAV next to each clip (`ffmpeg -i clip.mp4 -vn -acodec pcm_s16le -ar 16000
-ac 1 clip.wav`). **Do not** use upstream `generate_train_list` (it splits by
an HDTF name list, not by speaker); point the training config's list files
to `lists/train.txt` and `lists/val.txt`. `test.txt` is never used in
training; it drives the KPI benchmarks.

MuseTalk compatibility notes (check against your pinned upstream revision):

* `PortraitDataset` **skips the first line** of every list file and takes the
  first whitespace token of each following line, joined to the meta root.
  Upstream's own list writer has no header (so it silently loses one clip);
  `split.py` writes a `#` header line so no clip is lost.
* Clips with fewer than `T × 10` frames are skipped; with
  `n_sample_frames: 16` that is **160 frames = 6.4 s** at 25 fps, hence the
  QC minimum and the "> 7 s per take" rule.
* The stage-2 face-size check compares `min_face_size: 200` with the width of
  the union of the face box and the 68 landmarks of the first frame. QC's
  Haar box height is only a proxy for it; re-check after landmark extraction.
* Upstream segments with `-c copy`, which cuts only at key frames: a segment
  ends at the first key frame at or after `segment_time`. Upstream's
  conversion uses libx264 defaults (key frame at most every 250 frames =
  10 s, plus scene-cut key frames that shift that grid), so segments can
  exceed 30 s by up to 10 s. Converting with `-g 25 -sc_threshold 0` puts a
  key frame on every second, so segments are 30 s (measured: 25.02 s and
  25.00 s for `segment_time 25` with `-g 25`, vs 30.04 s with the
  defaults).

## Go / no-go data criteria

Example data targets for planning a study. Adjust to your protocol.

| Criterion | Threshold | Checked by |
|---|---|---|
| Training data | **≥ 10 h** of consented, QC-passed, de-duplicated speech | `split_manifest.json` → `train.hours` |
| Training speakers | **≥ 50** speakers | `train.speakers` |
| Test data | **≥ 2 h** from **≥ 20 speakers held out** of train and val | `test.hours`, `test.speakers`, speaker-disjointness check |
| Consent | every clip has a consent form; train/val clips `consent_train=yes`, test clips `consent_eval=yes`, public-subset clips `consent_publish_subset=yes` | `validate_provenance.py --split-dir lists` exit 0 |
| Provenance | every clip `studio` or `licensed_external` with a licence id and SHA-256 | `validate_provenance.py` exit 0 |
| Script coverage | every consonant ≥ 5, vowel ≥ 10, viseme V1–V11 ≥ 10 | `coverage.py` exit 0 (after linguist review) |

Because test speakers are held out, this means recruiting **≥ 75 speakers**
(≥ 50 train + ≥ 20 test + ≥ 5 val).

## Recording-script conventions

* Inventory (Majidi & Ternes 1999, *Handbook of the IPA*, pp. 124–125):
  23 consonants `p b t d k ɡ ʔ m n f v s z ʃ ʒ x q h tʃ dʒ r j l` (`q` = the
  merged ق/غ phoneme, sometimes written ɣ) and 6 vowels `i e æ ɒ o u`.
  `/ej/` and `/ow/` are vowel + glide; `w` is only allowed after `o`, is not
  counted as a consonant and is mapped to the rounded viseme V11.
* Broad transcription, IPA `ɡ` (U+0261) not ASCII `g`; word-initial glottal
  stop written explicitly (`ʔin`, `ʔæz`), also for ع/ء inside words
  (`sɒʔæt`); geminates as `Cː` (length is ignored by the counter); `[ŋ]`
  before velars written `n`; ezafe attached with a hyphen (`ketɒb-e`,
  `xɒne-je`); `t.ʃ` / `d.ʒ` for a stop + fricative that is not an affricate;
  `|` for a pause (V0).
* Each sentence has 6–14 words and the IPA keeps a **1:1 word alignment**
  with the Persian text (checked by `coverage.py`).
* Visemes: V0 sil; V1 p b m; V2 f v; V3 t d s z n l r; V4 ʃ ʒ tʃ dʒ;
  V5 k ɡ q x h ʔ; V6 i j; V7 e; V8 æ; V9 ɒ; V10 o; V11 u (+ w).
* The IPA gives the expected **formal-neutral reading** (e.g. `miʃævæd`, not
  `miʃe`). Speakers read naturally; the per-clip transcript must then be
  corrected to what was actually said, notably Tehrani `/ɒn/ → /un/` raising
  (`xɒne → xune`; `coverage.py` lists the 48 `ɒn` sites) and `væ → -o`.

Shipped-script coverage (70 sentences, 619 words, 3223 segments): minimum
consonant count 12 (`ʒ`), then `dʒ` 14, `tʃ` 17; minimum vowel count 44
(`u`); visemes V1 318, V2 99, V3 913, V4 110, V5 375, V6 252, V7 333,
V8 387, V9 278, V10 110, V11 48.

## Known limitations

* **The IPA and sentence choice need native-speaker/linguist review.** Coverage
  counts are of the expected reading, not of what speakers will say.
* The Haar frontal cascade is not landmark based: the "frontal ratio" is a
  crude yaw proxy (it stops firing beyond roughly ±30° yaw) and Haar box
  height only approximates MuseTalk's landmark-based face size. Beards,
  glasses and head coverings can lower detection rates; calibrate the 0.9
  ratios on the pilot sessions.
* The SNR is a percentile estimate (loud frames vs quiet frames). It assumes
  the clip contains pauses and over-states SNR for continuous speech;
  compare with the per-session room-tone recording.
* SyncNet thresholds (offset ≤ 1 frame, LSE-C ≥ 3.0) are lenient defaults,
  not calibrated on Persian data.
* Near-duplicate detection compares frames at the same relative positions,
  so trimmed or time-shifted copies with very different lengths are found
  only through the audio fingerprint (lags up to ±2 s, duration ratio ≥ 0.5).
  Comparison is all-pairs (O(N²)).
* `split.py` balances speaker counts per stratum, not hours.
