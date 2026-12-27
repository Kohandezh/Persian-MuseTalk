"""Prepare a local video and speech recording for upstream MuseTalk 1.5."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def run(repo, video, audio, output, python=sys.executable):
    repo = Path(repo).resolve()
    output = Path(output)
    if output.suffix.lower() != ".mp4" or output.exists():
        raise ValueError("Choose a new .mp4 output path")
    for filename in (video, audio, repo / "scripts/inference.py",
                     repo / "models/musetalkV15/unet.pth",
                     repo / "models/musetalkV15/musetalk.json"):
        if not Path(filename).is_file():
            raise FileNotFoundError(filename)

    # Upstream builds shell commands using media paths. Give it only simple,
    # generated paths relative to its own checkout, even for Persian filenames.
    with tempfile.TemporaryDirectory(dir=repo, prefix="fa_") as tmp:
        work = Path(tmp)
        prefix = work.name
        for source, dest, opts in [
            (video, "face.mp4", ["-map", "0:v:0", "-an", "-vf", "fps=25",
                                 "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p"]),
            (audio, "speech.wav", ["-map", "0:a:0", "-vn", "-ac", "1",
                                   "-ar", "16000", "-c:a", "pcm_s16le"]),
        ]:
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i",
                            str(Path(source).resolve()), *opts, "-map_metadata", "-1",
                            str(work / dest)], check=True)
        config = {"task_0": {"video_path": f"{prefix}/face.mp4",
                             "audio_path": f"{prefix}/speech.wav",
                             "result_name": "result.mp4"}}
        (work / "task.yaml").write_text(json.dumps(config), encoding="utf-8")
        subprocess.run([python, "-m", "scripts.inference", "--version", "v15",
                        "--inference_config", f"{prefix}/task.yaml",
                        "--result_dir", f"{prefix}/out",
                        "--unet_model_path", "models/musetalkV15/unet.pth",
                        "--unet_config", "models/musetalkV15/musetalk.json"],
                       cwd=repo, check=True)
        result = work / "out/v15/result.mp4"
        if not result.is_file() or not result.stat().st_size:
            raise RuntimeError("MuseTalk did not produce a video. Check its log.")
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                         "stream=codec_type", "-of", "json", str(result)])
        if not {"audio", "video"} <= {s["codec_type"] for s in json.loads(probe)["streams"]}:
            raise RuntimeError("Output is missing audio or video")
        output.parent.mkdir(parents=True, exist_ok=True)
        with result.open("rb") as src, output.open("xb") as dst:
            shutil.copyfileobj(src, dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("repo", "video", "audio", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--python", default=sys.executable,
                        help="Absolute path to Python in the upstream environment")
    try:
        run(**vars(parser.parse_args()))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")
