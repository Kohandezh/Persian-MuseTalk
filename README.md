# Persian-MuseTalk

Prepare Persian speech recordings, run [MuseTalk 1.5](https://github.com/TMElyralab/MuseTalk) locally, and compare lip-sync outputs on the same speakers and sentences.

This independent toolkit includes **70 Persian prompts** with draft IPA transcriptions, a speaker-disjoint dataset workflow, an inference launcher and a Persian-language rating interface. Bring your own licensed recordings and upstream installation. This release includes no recordings, model weights or Persian fine-tuned checkpoint.

## Try it without a GPU

Use Python 3.12 on Linux. From the repository root, run the following commands with the Python standard library alone.

```bash
python3 datasets/persian/coverage.py
python3 datasets/persian/validate_provenance.py datasets/persian/provenance_schema.csv
```

The [prompt list](datasets/persian/recording_script_fa.tsv) includes sentences such as **کتابخانه‌ی محله ساعت هشت صبح باز می‌شود.** The coverage tool counts consonants, vowels and groups of sounds with similar visible mouth movements. The bundled draft contains 619 words and 3,223 segments. All 11 non-silence groups meet the example thresholds. Have a native speaker review the script and transcriptions before recording.

The register contains two fictional rows to demonstrate the schema. Replace them with your own records and keep them outside version control. Passing validation checks the fields, not the authenticity of consent.

## Set up the research tools

Install FFmpeg with ffprobe and libx264. Node.js is optional for the browser logic test. Keep these dependencies separate from the upstream model environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

## Run a local baseline

Follow the [upstream installation guide](https://github.com/TMElyralab/MuseTalk#installation) in a separate checkout with its own environment, weights and supported GPU. Confirm that upstream inference works first. Use a writable, trusted checkout and a single speaking face with permission to use both the image and voice.

```bash
python run_musetalk.py --repo ../MuseTalk \
  --python /absolute/path/to/musetalk-env/bin/python \
  --video /path/to/face.mp4 --audio /path/to/persian.wav \
  --output results/baseline.mp4
python -m benchmarks.video_quality probe --video results/baseline.mp4
```

The launcher converts video to 25 fps and audio to 16 kHz mono, writes a temporary task configuration, runs upstream `scripts.inference` in v15 mode and verifies that the MP4 contains audio and video streams. It refuses to overwrite existing output. The supplied audio determines the speech. The launcher does not synthesize speech or train the model.

## Build a comparison

| Step | Where to start | What to check |
| --- | --- | --- |
| Plan recordings | [Persian recording protocol](datasets/persian/RECORDING_PROTOCOL_FA.md) | Review consent separately for training, evaluation and publication. |
| Prepare clips | [Dataset guide](datasets/persian/README.md) | Check audio and framing, review near duplicates, then split by speaker. |
| Compare outputs | [Benchmark guide](benchmarks/README.md) | Use the same held-out clips for each model. Report failed clips and timing offsets alongside LSE-D and LSE-C. |
| Collect human judgments | [Blinded rating study](benchmarks/mos/README.md) · [راهنمای فارسی](benchmarks/mos/PROTOCOL_FA.md) | Keep the condition key separate from rater materials. Report confidence intervals. |

For reconstruction, drive the video with its original audio. For a different utterance, pixel similarity to the original mouth is misleading. Use timing measurements and blinded ratings instead.

## Validation and limitations

The CPU suite exercises dataset checks, statistics, synthetic media, the rating interface and the launcher with a stand-in for the upstream model. Real-weight GPU inference and Persian lip-sync quality remain unverified in this release. SyncNet and FID require additional external software and weights. No model performance claims are made.

## Contributing

Persian transcription corrections, regional pronunciation notes and reproducible tests are welcome. Include the sentence ID and a short rationale for text changes. Use synthetic media for bug reports. Keep identifiable footage, consent records, keys and proprietary weights out of issues and pull requests.

## License and credit

Maintained by [Kohandezh](https://github.com/Kohandezh) · Kohan System Farda.

Released under the [MIT License](LICENSE). Credit to the [MuseTalk authors](https://github.com/TMElyralab/MuseTalk) and Tencent Music Entertainment Group. This independent project is unaffiliated with the upstream team. See [third-party notices](THIRD_PARTY_NOTICES.md) for external dependencies.
