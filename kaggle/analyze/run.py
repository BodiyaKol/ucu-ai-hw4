import subprocess
import sys
from pathlib import Path


REPO_URL = "https://github.com/BodiyaKol/ucu-ai-hw4"
WORK = Path("/kaggle/working")
REPO = WORK / "ucu-ai-hw4"


def main():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO)], check=True)
    subprocess.run(
        [
            sys.executable,
            "code/scripts/analyze_errors.py",
            "--preds-dir",
            "results/val_preds",
            "--out-dir",
            str(WORK),
        ],
        cwd=REPO,
        check=True,
    )


if __name__ == "__main__":
    main()