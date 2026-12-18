"""Run API, audio, bot and demo tests in the project's venv without shell activation.

Usage: .venv/Scripts/python.exe tools/test_local.py [pytest flags]
FFmpeg/ffprobe must be in PATH or alongside the venv interpreter.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = ["inference-api/tests", "inference-api/audio_module/tests", "inference-api/bot/tests", "FinalProject/tests"]


def main() -> int:
    scripts = ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    if not python.is_file():
        raise SystemExit("Создайте .venv и установите зависимости API и демонстрации.")
    env = dict(os.environ)
    env["PATH"] = str(scripts) + os.pathsep + env.get("PATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    missing = [binary for binary in ("ffmpeg", "ffprobe") if not shutil.which(binary, path=env["PATH"])]
    if missing:
        raise SystemExit("Установите FFmpeg/ffprobe в PATH или .venv/Scripts: " + ", ".join(missing))
    return subprocess.call(
        [str(python), "-m", "pytest", "-q", "-p", "no:cacheprovider", *SUITES, *sys.argv[1:]], cwd=ROOT, env=env
    )


if __name__ == "__main__":
    raise SystemExit(main())
