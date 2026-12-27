# KPI-06 MOS study kit

The sample study uses a mean above 4.0 with at least 20 independent raters.

This folder contains everything needed to run that human rating study for
the Persian audio-driven lip-sync (talking-face) model as a **blinded,
randomised Absolute Category Rating (ACR) test**, and to compute the KPI with
confidence intervals. **No MOS has been measured yet.** Nothing in this folder
produces a score by itself; every number in a report comes from rater result
files.

Persian protocol for the study team and ethics/consent review:
[`PROTOCOL_FA.md`](PROTOCOL_FA.md).

| File | Purpose |
|---|---|
| [`make_playlists.py`](make_playlists.py) | Clip list → one blinded, seeded, randomised playlist (manifest) per rater + the private key |
| [`rating_app.html`](rating_app.html) | Self-contained Persian (RTL) rating page; raters open it in a browser, results are downloaded as JSON |
| [`analyze_mos.py`](analyze_mos.py) | Result files + key → screening, MOS per condition/question, 95 % CIs, KPI-06 verdict (JSON + Markdown) |
| [`PROTOCOL_FA.md`](PROTOCOL_FA.md) | Study protocol in Persian (recruitment, consent, procedure, analysis) |
| `../../tests/test_mos.py` | Synthetic tests for all three components |

Requirements: Python ≥ 3.10, numpy (bootstrap CI). scipy is optional (t
quantile; an exact built-in fallback is used without it). The rating page
needs only a current browser.

## End-to-end workflow

### 1. Prepare the clips

* **Conditions.** `real` (original recordings, upper anchor),
  `baseline_musetalk15` (unmodified MuseTalk 1.5) and `persian_finetuned`
  (the model judged for KPI-06). Use the same sentences for every condition
  (paired design) so condition differences are not confounded with content.
* **Test material.** Speakers and sentences from the frozen,
  speaker-independent Persian test split (never seen in training). 8–12 s per
  clip, cut at sentence boundaries, face visible throughout.
* **Encoding parity (blinding).** Pass *every* clip — including `real` —
  through the same crop/resize/encode chain: same resolution, 25 fps, H.264 +
  AAC in `.mp4`, same quality setting and loudness. Different containers,
  resolutions or bitrates both bias ratings and can reveal the condition.
  Example:

  ```bash
  ffmpeg -i in.mp4 -vf "scale=512:512:flags=lanczos,fps=25" -c:v libx264 -crf 18 \
         -pix_fmt yuv420p -c:a aac -b:a 128k -ar 48000 -af loudnorm=I=-23:TP=-2 out.mp4
  ```

* **Attention checks** (≥ 2 per rater, never analysed as test clips):
  * `attention_low` — a real clip whose audio is replaced with a *different*
    sentence of the same speaker
    (`ffmpeg -i video.mp4 -i other.wav -map 0:v -map 1:a -shortest …`). Only
    detectable with sound on, so it doubles as an "audio is audible" check.
  * `attention_high` — an unprocessed real recording of a held-out sentence
    not used elsewhere in the study.
* **Training** (`training`, ≥ 1, never analysed): a clip outside the test set;
  two or three spanning the quality range are better than one.

### 2. Write the clip list (`clips.csv`, UTF-8)

```csv
clip_id,condition,path,speaker_id,sentence_id,role
real_spk01_s001,real,clips/real/spk01_s001.mp4,spk01,s001,test
base_spk01_s001,baseline_musetalk15,clips/base/spk01_s001.mp4,spk01,s001,test
ft_spk01_s001,persian_finetuned,clips/ft/spk01_s001.mp4,spk01,s001,test
attn_low_1,attention,clips/checks/mismatch_1.mp4,spk90,s900,attention_low
attn_high_1,real,clips/checks/real_1.mp4,spk91,s901,attention_high
train_1,training,clips/train/train_1.mp4,spk92,s902,training
```

`path` may also be named `url`, `file` or `src`; relative paths are resolved
against the CSV's folder. A JSON list with the same keys is also accepted. An
optional `attention_question` column (`overall`/`lipsync`/`visual`, default
`lipsync`) selects the question an attention check is scored on.

### 3. Generate playlists

```bash
python -m benchmarks.mos.make_playlists --clips clips.csv --out study \
    --raters 30 --per-condition 20 --target persian_finetuned
```

Output:

```text
study/PRIVATE_key.json        opaque id -> condition, seed, screening rules   (NEVER share)
study/rater_codes.csv         rater code -> manifest (coordinator only)
study/rater_bundle/           give ONLY this folder to raters
    index.html                copy of rating_app.html
    manifests/<CODE>.json     one playlist per rater: opaque ids + media paths only
    media/<opaque id>.mp4     copies of the clips under opaque names
```

* The seed (random by default) is printed and stored in the key; rerunning
  with `--seed N` and the same clip list reproduces every file byte for byte.
  Treat the seed as secret: opaque ids are a keyed hash of it.
* The generator **fails** if blinding could be broken: a key path inside the
  bundle, different file types across conditions, or (with
  `--media-mode reference`) paths/URLs containing a condition name. It refuses
  to overwrite an existing key (`--force` to override) because manifests
  already handed out would be orphaned.
* Design shortfalls (< 30 clips or < 10 speakers per condition, < 24 rater
  playlists) are printed as warnings and recorded in the key.
* The screening thresholds (`--attention-low-max 2`, `--attention-high-min 4`,
  `--max-attention-failures 0`) and the target condition are written to the
  key here, i.e. **pre-registered before any data is collected**.

### 4. Pilot (not counted)

Two or three people who are *not* raters run the bundle end to end on the
devices/browsers raters will use: playback, duration, wording, the download.
Fix problems, then regenerate with the same seed if the clip list is unchanged.

### 5. Run the sessions

Give each rater one code from `rater_codes.csv` and access to the bundle,
either

* **hosted** on a local static server (requests may be logged):
  `python -m http.server 8000 --bind 127.0.0.1 --directory study/rater_bundle` →
  `http://127.0.0.1:8000/` — the page loads `manifests/<CODE>.json` automatically
  after the code is entered; or
* **offline**: send the zipped `rater_bundle/`; the rater opens `index.html`
  from disk and picks `manifests/<CODE>.json` with the file picker. If a
  browser refuses to play local media, the rater can also pick the `media`
  folder (link "ویدیوها پخش نمی‌شوند؟").

Flow for the rater: code → consent/instructions → training clip(s) → clips one
by one (each must play to the end before the questions unlock; replay
allowed) → break offered every 15 clips → "download results". Progress is
autosaved in the browser, so closing the tab and re-entering the code resumes
the session. A "backup download" link is available at any time; re-exports of
the same session are recognised by `session_id` and collapsed in the analysis.

Questions (ACR, ۵ عالی، ۴ خوب، ۳ متوسط، ۲ ضعیف، ۱ بد):

1. **Overall quality / naturalness — the primary MOS question used for KPI-06**
2. Lip-sync with speech (secondary)
3. Visual quality (secondary)

plus an optional free-text comment.

### 6. Collect and analyse

Put every received file (`mos_result_<CODE>_<manifest>.json`) in one folder,
unedited, then:

```bash
python -m benchmarks.mos.analyze_mos --results study/results \
    --key study/PRIVATE_key.json --json mos_report.json --markdown mos_report.md
```

Exit code 0 = analysis ran (read the verdict in the report), 1 = no result
files, 2 = missing/invalid inputs.

### 7. Report

For a restricted internal record, attach `mos_report.md`/`.json`, `PRIVATE_key.json`'s `study_id`, seed and
`clip_list_sha256`, the clip list, the version of `rating_app.html` (git
commit) as the questionnaire, recruitment summary, and the dates of data
collection. Report all conditions, not only the target.

## Study design (recommended minimum)

| Item | Recommendation |
|---|---|
| Raters recruited | ≥ 24 (30 preferred) so ≥ 20 remain after exclusions |
| Clips | ≥ 30 per condition, from ≥ 10 speakers (mixed gender/age), same sentences across conditions |
| Clip length | 8–12 s |
| Per rater | every condition; `--per-condition 20` (60 test clips + 2 checks + training ≈ 30–35 min) or all clips if the session stays ≤ 45 min |
| Ratings per clip | raters × per-condition ÷ clips per condition (e.g. 30 × 20 ÷ 30 = 20) |
| Order | independent random order per rater; no sentence twice in a row; checks spread over the session, never first |
| Breaks | offered every 15 clips; sessions > 45 min should be split |

## Rater recruitment

* **Independent**: not project staff, contractors or students working on the
  project, not relatives of staff, not speakers recorded for the dataset, no
  involvement in model development. One rater code per person.
* Native or fluent Persian speaker, adult (≥ 18).
* Self-reported normal hearing and normal or corrected-to-normal vision.
* Naive with respect to lip-sync/video-quality research (no professional
  quality assessment or face-synthesis work).
* Has not taken part in the pilot.
* Record recruitment channel and eligibility answers separately from results
  (see data handling).

## Viewing and listening conditions

Following the intent of ITU-T P.800 / P.910 for remote sessions:

* Quiet room; headphones (preferred) or good speakers at a comfortable,
  constant volume set during training.
* Laptop/desktop screen (≥ 13″) preferred; phones are supported but should be
  the exception and are visible in the result file (`environment`).
* Normal indoor lighting, no glare; browser in the foreground; other audio
  sources off. The page shows clips on a neutral grey surround.
* No time pressure; breaks are offered.

## Consent and data handling

* The page shows a Persian information/consent text (purpose, duration,
  voluntary participation, right to stop, what is stored) and requires an
  explicit tick before starting; the consent time is stored.
* **Stored per rater**: rater code, ratings, optional comments, timestamps,
  play counts, clip durations, playback coverage, breaks, browser user agent,
  language and screen/viewport size. **Not stored**: name, contact, IP
  address, audio or camera data. The page sends nothing over the network
  except loading its own manifest and media; results leave the device only
  when the rater sends the downloaded file. If the bundle is hosted, disable
  or delete the web server's access logs (they contain IP addresses).
* The link between a rater code and a person (needed for eligibility or
  compensation) is kept by the coordinator only, separately from results,
  and destroyed once compensation is complete.
* Results are stored in an access-restricted project location; the private
  key is stored separately from the bundle. Raters may withdraw by quoting
  their code until the analysis date fixed in advance.
* Raters can clear the browser's site data after sending their file.
* Only aggregate results are reported.

## Analysis

1. **Re-exports** of the same session (`session_id`) are collapsed (the most
   complete, latest export is kept) — not an exclusion.
2. **Screening**, in this order; every reason is reported per file:

   | Rule | Excluded when |
   |---|---|
   | `wrong_study` | `study_id` differs from the key |
   | `unknown_manifest` | manifest id not in the key |
   | `rater_code_mismatch` | rater code ≠ the code the manifest was issued to |
   | `item_mismatch` | item ids differ from the manifest |
   | `incomplete` | not finished, or any clip lacks a valid 1–5 rating on any question |
   | `duplicate_rater_code` | a later complete session of a code that already has one (the first complete session by start time counts — retries cannot replace a failed session) |
   | `failed_attention_check` | more than `max_attention_failures` checks failed (`attention_low` rated > 2 or `attention_high` rated < 4 on the check question) |
   | `zero_variance` | all test-clip ratings on the primary question are identical |

   Thresholds come from the key (pre-registered). Command-line overrides
   (`--attention-low-max` etc.) are allowed but listed as **deviations** in
   the report.
3. **MOS** per condition and question = mean of all valid ratings of test
   clips (attention and training clips never count). The report also gives
   SD, number of ratings, raters, clips and speakers, and a rating histogram.
4. **Primary 95 % CI**: Student t over **per-rater means**,
   `mean ± t(0.975, n−1)·s/√n` with n = valid raters — each person counts once,
   matching "20 independent users". With the balanced design every rater
   rates the same number of clips per condition, so the mean of rater means
   equals the MOS (a warning is printed otherwise).
5. **Secondary 95 % CI**: two-way bootstrap resampling raters *and* clips
   with replacement (2000 resamples, percentile, fixed seed) — also reflects
   clip-sampling variability.
6. **KPI-06 verdict** (target condition, primary question):

   | Status | Condition |
   |---|---|
   | `PASS` | valid raters ≥ 20 **and** MOS > 4.0 |
   | `FAIL` | valid raters ≥ 20 and MOS ≤ 4.0 (a MOS of exactly 4.0 fails; compared as an exact fraction of integer ratings) |
   | `INSUFFICIENT_RATERS` | fewer than 20 valid raters (MOS shown as provisional) |
   | `NOT_MEASURED` | no valid ratings for the target condition |

   Whether the CI lower bound is > 4.0 is reported alongside as the stronger
   statement; the example protocol itself only fixes the mean.

## Limitations

* Independence, age and normal hearing/vision are self-reported; the kit can
  enforce one session per code, not one code per person — that is a
  recruitment control.
* Remote sessions are less controlled than a lab; device and screen size are
  logged, not enforced. Attention checks catch inattentive or muted raters
  but not every kind of low effort.
* Playback gating requires ≥ 95 % of the clip to have actually played; it
  cannot verify that the rater looked at the screen.
* MOS depends on context: including `real` clips anchors the scale and can
  lower the scores of generated clips. Conditions, clips and the target must
  be fixed before data collection and must not be changed after seeing
  results.
* The ACR scale is ordinal; the mean and t-interval treat it as interval
  data, as is standard practice for MOS.
* Autosave is per browser/device; switching device starts a new session
  (only the first complete session counts).
* Use H.264/AAC `.mp4` for broad browser support; the page does not
  transcode.

## Methodological references

* ITU-T Recommendation P.800 — Absolute Category Rating (ACR) method and
  5-point opinion scale.
* ITU-T Recommendation P.910 — subjective video quality assessment for
  multimedia applications (viewing conditions, ACR for video).
