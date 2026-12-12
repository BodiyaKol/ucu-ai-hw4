import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODE = "smoke"
JOBS = {
    "smoke": [
        ("smoke_eager", "val", 20),
        ("smoke_eager_flex", "val", 20),
        ("smoke_eager_triton", "val", 20),
        ("smoke_hf", "val", 20),
    ],
    "full": [
        ("m2_cot_mamay", "val", None),
        ("m2_cot_gemma", "val", None),
        ("m2_cot_mamay", "test", None),
    ],
}

REPO_URL = "https://github.com/BodiyaKol/ucu-ai-hw4"
WORK = Path("/kaggle/working")
REPO = WORK / "repo"
REPORT = WORK / "m2_report.txt"


def set_hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print(f"WARNING: could not read HF_TOKEN secret ({e}); gated models may fail")


def find_data_dir():
    hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    if not hits:
        sys.exit("ERROR: train.csv not found under /kaggle/input "
                 "(is the competition attached as a data source?)")
    return str(Path(hits[0]).parent)


def run(cmd, report, cwd=None):
    """Run a command, streaming its output to stdout and the report. Returns the exit code."""
    header = f"\n$ {' '.join(cmd)}\n"
    print(header, end="", flush=True)
    report.write(header)
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
        report.write(line)
    report.flush()
    return proc.wait()


def main():
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"  # inherited by all subprocesses
    set_hf_token()
    data_dir = find_data_dir()
    print(f"MODE={MODE} data_dir={data_dir}")

    with open(REPORT, "w", encoding="utf-8") as report:
        run([sys.executable, "-m", "pip", "install", "-q", "vllm"], report)
        run([sys.executable, "-c",
             "import vllm, torch, transformers; "
             "print('vllm', vllm.__version__, '| torch', torch.__version__, "
             "'| transformers', transformers.__version__)"], report)
        run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], report)

        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO)], check=True)
        try:
            # each job is a separate process so GPU memory is freed between models
            for cfg, split, limit in JOBS[MODE]:
                cmd = [sys.executable, "code/scripts/run_infer.py",
                       "--config", f"code/configs/infer/{cfg}.yaml",
                       "--split", split, "--data-dir", data_dir]
                if limit:
                    cmd += ["--limit", str(limit)]
                code = run(cmd, report, cwd=REPO)
                if code != 0:
                    msg = f"JOB FAILED: {cfg} {split} (exit {code})\n"
                    print(msg, flush=True)
                    report.write(msg)
                elif MODE == "smoke":
                    msg = f"FIRST WORKING CONFIG: {cfg}\n"
                    print(msg, flush=True)
                    report.write(msg)
                    break

            for src_dir in (REPO / "outputs", REPO / "results" / "metrics"):
                for path in src_dir.glob("*"):
                    if path.is_file():
                        shutil.copy(path, WORK / path.name)
        finally:
            shutil.rmtree(REPO, ignore_errors=True)


if __name__ == "__main__":
    main()
