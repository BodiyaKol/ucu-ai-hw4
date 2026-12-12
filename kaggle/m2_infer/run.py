import glob
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

MODE = "smoke"
# one queue per GPU; job = (config, split, limit, shard "id/num" or None)
QUEUES = {
    "smoke": [
        [("m2_cot_mamay", "val", 20, None)],
        [("m2_cot_gemma", "val", 20, None)],
    ],
    "full": [
        [("m2_cot_mamay", "val", None, None), ("m2_cot_mamay", "test", None, "0/2")],
        [("m2_cot_gemma", "val", None, None), ("m2_cot_mamay", "test", None, "1/2")],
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


def job_cmd(cfg, split, limit, shard, data_dir):
    cmd = [sys.executable, "code/scripts/run_infer.py",
           "--config", f"code/configs/infer/{cfg}.yaml",
           "--split", split, "--data-dir", data_dir]
    if limit:
        cmd += ["--limit", str(limit)]
    if shard:
        shard_id, num_shards = shard.split("/")
        cmd += ["--shard-id", shard_id, "--num-shards", num_shards]
    return cmd


def run_queue(gpu, jobs, data_dir, log_path):
    """Run jobs sequentially on one GPU; each job is its own process so memory is freed."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    with open(log_path, "w", encoding="utf-8") as log:
        for job in jobs:
            cmd = job_cmd(*job, data_dir)
            log.write(f"\n$ {' '.join(cmd)}\n")
            log.flush()
            print(f"[gpu{gpu}] start {job}", flush=True)
            code = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log,
                                    stderr=subprocess.STDOUT).wait()
            if code != 0:
                log.write(f"JOB FAILED: {job} (exit {code})\n")
                log.flush()
            print(f"[gpu{gpu}] {'FAILED' if code else 'done'} {job} (exit {code})", flush=True)


def main():
    set_hf_token()
    data_dir = find_data_dir()
    print(f"MODE={MODE} data_dir={data_dir}")

    with open(REPORT, "w", encoding="utf-8") as report:
        run([sys.executable, "-m", "pip", "install", "-q", "unsloth"], report)
        run([sys.executable, "-c",
             "import unsloth, torch, transformers; "
             "print('unsloth', unsloth.__version__, '| torch', torch.__version__, "
             "'| transformers', transformers.__version__)"], report)
        run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], report)

        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO)], check=True)
        try:
            log_paths = [WORK / f"m2_gpu{gpu}.log" for gpu in range(len(QUEUES[MODE]))]
            threads = [threading.Thread(target=run_queue, args=(gpu, jobs, data_dir, log_paths[gpu]))
                       for gpu, jobs in enumerate(QUEUES[MODE])]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            for path in log_paths:
                text = f"\n===== {path.name} =====\n" + path.read_text(encoding="utf-8")
                print(text, flush=True)
                report.write(text)
            report.flush()

            if MODE == "full":
                run([sys.executable, "code/scripts/merge_shards.py", "--exp-id", "m2_cot_mamay",
                     "--split", "test", "--data-dir", data_dir], report, cwd=REPO)

            for src_dir in (REPO / "outputs", REPO / "results" / "metrics"):
                for path in src_dir.glob("*"):
                    if path.is_file():
                        shutil.copy(path, WORK / path.name)
        finally:
            shutil.rmtree(REPO, ignore_errors=True)


if __name__ == "__main__":
    main()
