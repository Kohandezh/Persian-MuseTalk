# Evaluate lip-sync outputs

These scripts take locally generated videos. Run the commands from the repository root.
The measurement tools report raw metrics. Except for the example human study, optional
pass thresholds in [targets.py](targets.py) default to unset. A null verdict means
no threshold was specified or a measurement was unavailable.

| Question | Tool | Interpretation |
|---|---|---|
| How long does a request take? | `latency.py` | Include failures, warm-up policy and input duration. |
| Does speech line up with the mouth? | `lip_sync.py` | Lower LSE-D, higher LSE-C. Report failed clips and offsets. |
| Does the reconstruction resemble the reference? | `video_quality.py ssim` | Higher SSIM on aligned frames. |
| How similar are the frame distributions? | `video_quality.py fid` | Lower FID. Keep sample size and sampling policy fixed. |
| How do people rate the output? | [Listening and viewing study](mos/README.md) | Report blinded ratings with confidence intervals. |

Use `video_quality.py probe` for file properties. Measure generation speed separately
by dividing generated frame count by elapsed inference time.

> **LSE caveat (found during validation):** LSE-D/LSE-C are taken at the best
> audio/video offset within ±15 frames, so a constant A/V offset is *not*
> penalised. Always report `av_offset` alongside LSE and gate it separately.

## Measurement protocol

1. **Test set.** A frozen, speaker-independent Persian test split (speakers
   never seen in training), 25 fps, face visible, 16 kHz mono audio. Record
   the list of clips and its SHA-256 manifest with every report.
2. **Settings.**
   * *Reconstruction* (for SSIM/FID and LSE): drive each test video with its
     own audio and compare to the original frames.
   * *Cross-audio* (for LSE only): drive each test video with audio from a
     different speaker; no pixel reference exists, so SSIM is not computed.
3. **Baseline first.** Run the same protocol on unmodified MuseTalk 1.5 and
   report it next to the fine-tuned model. Improvements must be stated as
   deltas against that baseline, not as absolute claims.
4. **Hardware.** Latency/FPS are only valid on the hardware named in the
   report. Record the device, precision, software versions and batch size.
5. **Variability.** Report mean, standard deviation and sample count; for
   latency also median, p95 and the 95 % CI half-width (`latency.py`).

## Commands

Replace the sample paths and inference command with your own. For FID install `pytorch-fid` in a compatible PyTorch environment. Use trusted local paths and software for SyncNet.

```bash
# KPI-01 — command mode (includes process start-up; prefer an in-process
# call of benchmarks.latency.measure_latency for a warm service)
python -m benchmarks.latency --cmd "python infer.py --audio {audio} --out {out}" \
    --audio test_16k_mono.wav --runs 100 --hardware "1x A100 80GB" --json latency.json

# KPI-02/03 — needs a checkout of https://github.com/joonson/syncnet_python
# (MIT) with the weights fetched by its download_model.sh
python -m benchmarks.lip_sync --syncnet-dir /opt/syncnet_python \
    --videos gen/*.mp4 --json lse.json

# KPI-05 — reconstruction setting, per video
python -m benchmarks.video_quality ssim --gen gen/clip01.mp4 --ref ref/clip01.mp4

# KPI-04 — all frames of all clips (≥ 2048 frames per side recommended)
python -m benchmarks.video_quality fid --gen gen/*.mp4 --ref ref/*.mp4 --device cuda
```

## KPI-06 MOS (human evaluation)

At least 20 independent raters (not project staff), each rating a randomised,
blinded set of clips (generated and real, mixed) on a 1–5 scale for lip-sync
naturalness and visual quality. Report the mean with a 95 % confidence
interval, the number of raters, the number of ratings, the clip list and the
questionnaire.

The study kit is in [`mos/`](mos/README.md) (protocol in Persian:
[`mos/PROTOCOL_FA.md`](mos/PROTOCOL_FA.md)). The primary MOS question is
overall quality / naturalness; lip-sync and visual quality are secondary.
KPI-06 is `PASS` only with ≥ 20 valid raters after exclusions and MOS > 4.0.

```bash
python -m benchmarks.mos.make_playlists --clips clips.csv --out study --raters 30
# raters use study/rater_bundle/ (never share study/PRIVATE_key.json)
python -m benchmarks.mos.analyze_mos --results study/results \
    --key study/PRIVATE_key.json --json mos_report.json --markdown mos_report.md
```

## Third-party tools

* `syncnet_python` — Joon Son Chung, MIT License (not vendored).
* `pytorch-fid` — Apache-2.0 (pip dependency, optional).
* `scikit-image` — BSD-3-Clause (SSIM).
