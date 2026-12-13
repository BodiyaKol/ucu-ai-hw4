"""Publish a saved LoRA adapter and model card to the Hugging Face Hub."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--card", required=True)
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set")
    adapter_dir = Path(args.adapter_dir)
    card = Path(args.card)
    if not adapter_dir.is_dir():
        raise SystemExit(f"adapter directory not found: {adapter_dir}")
    if not card.is_file():
        raise SystemExit(f"model card not found: {card}")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        folder_path=str(adapter_dir),
        ignore_patterns=["__pycache__/*", "checkpoint-*/**"],
    )
    api.upload_file(
        repo_id=args.repo_id,
        path_or_fileobj=str(card),
        path_in_repo="README.md",
    )
    print(f"published adapter and model card to {args.repo_id}")


if __name__ == "__main__":
    main()