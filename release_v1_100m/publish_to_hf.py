"""Upload Evolve-LLM v1 (100M) weights, tokenizer, benchmark & Model Card to Hugging Face Hub.

Usage (PowerShell):
    $env:HF_TOKEN = "hf_YOUR_WRITE_TOKEN"
    python release_v1_100m/publish_to_hf.py --repo-id YOUR_HF_USERNAME/evolve-llm-100m-v1

Zero secrets are stored in this file.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish Evolve-LLM v1 (100M) to Hugging Face Hub")
    parser.add_argument("--repo-id", required=True, help="Target HF model repo, e.g. username/evolve-llm-100m-v1")
    parser.add_argument("--private", action="store_true", help="Create as private repo (default: public)")
    parser.add_argument("--dry-run", action="store_true", help="Verify files exist without uploading")
    args = parser.parse_args()

    files_to_upload = [
        (ROOT / "release_v1_100m" / "MODEL_CARD_HF.md", "README.md"),
        (ROOT / "data" / "checkpoints" / "evolve_100m_best.pt", "evolve_100m_sft5_best.pt"),
        (ROOT / "data" / "checkpoints" / "chinchilla_2b" / "evolve_100m_best.pt", "evolve_100m_base_2b.pt"),
        (ROOT / "data" / "tokenizer" / "tokenizer.json", "tokenizer/tokenizer.json"),
        (ROOT / "data" / "tokenizer" / "metadata.json", "tokenizer/metadata.json"),
        (ROOT / "data" / "checkpoints" / "hard_benchmark_report.json", "hard_benchmark_report.json"),
    ]

    total_bytes = 0
    for src, dst in files_to_upload:
        if not src.exists():
            raise FileNotFoundError(f"Missing required release file: {src}")
        sz = src.stat().st_size
        total_bytes += sz
        print(f"  READY: {dst:32s} <- {src.name} ({sz / 1e6:.2f} MB)")
    print(f"Total upload size: {total_bytes / 1e6:.2f} MB")

    if args.dry_run:
        print("DRY RUN OK — zero files uploaded.")
        return 0

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN env var missing. Create a free WRITE token at https://huggingface.co/settings/tokens "
            "and run: $env:HF_TOKEN='hf_...'; python release_v1_100m/publish_to_hf.py --repo-id <user>/evolve-llm-100m-v1"
        )

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    for src, dst in files_to_upload:
        print(f"Uploading {dst} ...")
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=dst,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Upload {dst} (Evolve-LLM v1 100M release)",
        )
    print(f"\nLIVE ON HUGGING FACE: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
