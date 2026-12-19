import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent

subprocess.run(
    [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT / "app.py")
    ],
    cwd=str(ROOT),
    check=True
)
