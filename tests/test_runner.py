"""CPU integration test with FFmpeg and a local stand-in for MuseTalk."""
import shutil
import subprocess

import pytest

from run_musetalk import run


def test_no_overwrite(tmp_path):
    path = tmp_path / "keep.mp4"
    path.write_bytes(b"keep")
    with pytest.raises(ValueError):
        run(tmp_path, path, path, path)
    assert path.read_bytes() == b"keep"


@pytest.mark.skipif(not all(map(shutil.which, ("ffmpeg", "ffprobe"))), reason="needs FFmpeg")
def test_local_run(tmp_path):
    repo = tmp_path / "upstream"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/__init__.py").touch()
    model = repo / "models/musetalkV15"
    model.mkdir(parents=True)
    for name in ["unet.pth", "musetalk.json"]:
        (model / name).touch()
    (repo / "scripts/inference.py").write_text("""
import json, pathlib, subprocess, sys, wave
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
assert args['--version'] == 'v15'
task = json.loads(pathlib.Path(args['--inference_config']).read_text())['task_0']
with wave.open(task['audio_path']) as audio:
    assert audio.getframerate() == 16000 and audio.getnchannels() == 1
dest = pathlib.Path(args['--result_dir']) / 'v15'
dest.mkdir(parents=True)
subprocess.run(['ffmpeg', '-v', 'error', '-i', task['video_path'], '-i',
                task['audio_path'], '-c:v', 'copy', str(dest / task['result_name'])],
               check=True)
""", encoding="utf-8")
    src = tmp_path / "گفتار فارسی (۱).mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=30",
                    "-f", "lavfi", "-i", "sine", "-t", "0.4", str(src)], check=True)
    out = tmp_path / "out.mp4"
    run(repo, src, src, out)
    assert out.stat().st_size > 0
    assert not list(repo.glob("fa_*"))
    (repo / "scripts/inference.py").write_text("pass\n")
    with pytest.raises(RuntimeError, match="did not produce"):
        run(repo, src, src, tmp_path / "missing.mp4")
    assert not list(repo.glob("fa_*"))
