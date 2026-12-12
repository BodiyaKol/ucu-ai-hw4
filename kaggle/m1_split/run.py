import glob
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/BodiyaKol/ucu-ai-hw4"
WORK = Path("/kaggle/working")
REPO = WORK / "repo"
REPORT = WORK / "m1_report.txt"


def find_data_dir():
    hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    if not hits:
        sys.exit("ERROR: train.csv not found under /kaggle/input "
                 "(is the competition attached as a data source?)")
    return str(Path(hits[0]).parent)


def run(cmd, report):
    header = f"$ {' '.join(cmd)}\n"
    result = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    report.write(header + result.stdout + "\n")
    report.flush()
    print(header + result.stdout, flush=True)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd, result.stdout)


def main():
    data_dir = find_data_dir()
    print(f"data_dir={data_dir}")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO)], check=True)
    try:
        with open(REPORT, "w", encoding="utf-8") as report:
            run([sys.executable, "code/scripts/make_split.py", "--data-dir", data_dir], report)
            run([sys.executable, "code/scripts/eda.py", "--data-dir", data_dir], report)
            run([sys.executable, "-m", "pytest", "-q"], report)
        shutil.copy(REPO / "splits" / "val_ids.csv", WORK / "val_ids.csv")
    finally:
        shutil.rmtree(REPO, ignore_errors=True)


if __name__ == "__main__":
    main()
