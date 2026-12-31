"""Train the custom Hindi-English-Hinglish BPE tokenizer and build NumPy shards.

Usage:
    python scripts/train_tokenizer.py --data-dir data/raw_text --vocab-size 16384 --build-shards
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_engine.tokenizer import CustomBPETokenizer, EOS_TOKEN  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


VERIFICATION_SAMPLES: list[tuple[str, str]] = [
    (
        "English",
        "Transformers learn long-range dependencies via multi-head self-attention across thousands of tokens.",
    ),
    (
        "Hindi (Devanagari)",
        "कृत्रिम बुद्धिमत्ता और विज्ञान के क्षेत्र में भारत ने अंतरिक्ष अनुसंधान में उल्लेखनीय प्रगति की है।",
    ),
    (
        "Hinglish",
        "Aaj hum Evolve-LLM ke liye apna custom tokenizer train kar rahe hain jo Hindi, English aur code sab samjhega!",
    ),
    (
        "Python Code",
        "def attention(q, k, v):\n    scores = (q @ k.T) / (q.shape[-1] ** 0.5)\n    return scores.softmax(-1) @ v",
    ),
    (
        "Chat Special Tokens",
        "<|system|>Helpful AI<|end|>\n<|memory|>User likes Python.<|end|>\n<|user|>Namaste!<|end|>\n<|assistant|>Namaste! Kaise madad karoon?<|end|>",
    ),
    (
        "Emoji & Numbers",
        "Pi ≈ 3.14159 | Cost: ₹1,250 | Rocket launch 🚀🔥 2026!",
    ),
]


def _collect_text_files(data_dir: Path) -> list[Path]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    files = sorted(p for p in data_dir.rglob("*.txt") if p.is_file() and p.stat().st_size > 0)
    if not files:
        raise FileNotFoundError(f"No non-empty .txt files found under {data_dir}")
    return files


def _verify_tokenizer(tokenizer: CustomBPETokenizer) -> bool:
    """Run round-trip encode/decode verification and print compression metrics."""
    print("\n=== Tokenizer Verification ===")
    print(f"Actual vocab size: {tokenizer.vocab_size}")
    print(f"Special tokens: {tokenizer.special_tokens}")

    all_ok = True
    total_chars = 0
    total_bytes = 0
    total_tokens = 0
    total_unk = 0

    for label, sample in VERIFICATION_SAMPLES:
        ids = tokenizer.encode(sample)
        unk_count = sum(1 for i in ids if i == tokenizer.unk_token_id)
        keep_special = label == "Chat Special Tokens"
        decoded = tokenizer.decode(ids, skip_special_tokens=not keep_special)
        expected = unicodedata.normalize("NFKC", sample)
        exact_match = decoded == expected
        if not exact_match or unk_count > 0:
            all_ok = False

        n_chars = len(sample)
        n_bytes = len(sample.encode("utf-8"))
        n_tokens = len(ids)
        chars_per_tok = n_chars / max(n_tokens, 1)

        total_chars += n_chars
        total_bytes += n_bytes
        total_tokens += n_tokens
        total_unk += unk_count

        status = "PASS" if (exact_match and unk_count == 0) else "FAIL"
        print(
            f"  [{status}] {label:20s} | tokens={n_tokens:3d} | "
            f"chars/tok={chars_per_tok:4.2f} | unk={unk_count} | exact_nfkc={exact_match}"
        )
        if not exact_match:
            print(f"      expected: {expected!r}")
            print(f"      decoded : {decoded!r}")

    avg_chars_per_tok = total_chars / max(total_tokens, 1)
    avg_bytes_per_tok = total_bytes / max(total_tokens, 1)
    print(
        f"Overall: {total_chars} chars, {total_bytes} bytes -> {total_tokens} tokens | "
        f"{avg_chars_per_tok:.2f} chars/token | {avg_bytes_per_tok:.2f} bytes/token | total_unk={total_unk}"
    )
    return all_ok


def build_shards(
    tokenizer: CustomBPETokenizer,
    files: list[Path],
    shard_dir: Path,
    val_ratio: float = 0.05,
) -> dict:
    """Pre-tokenize corpus files into flat ``train.npy`` and ``val.npy`` shards."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    shard_dir.mkdir(parents=True, exist_ok=True)
    dtype = np.uint16 if tokenizer.vocab_size <= 65535 else np.uint32
    eos_id = tokenizer.eos_token_id

    all_doc_tokens: list[list[int]] = []
    file_summary: list[dict] = []

    for path in tqdm(files, desc="Tokenizing corpus", unit="file"):
        text = path.read_text(encoding="utf-8")
        # Split on explicit <|eos|> markers placed by collect_data.py, falling back to full file.
        raw_docs = [seg.strip() for seg in text.split(EOS_TOKEN) if seg.strip()]
        if not raw_docs:
            continue

        batch_ids = tokenizer.encode_batch(raw_docs)
        file_tok_count = 0
        for ids in batch_ids:
            doc_with_eos = ids + [eos_id]
            all_doc_tokens.append(doc_with_eos)
            file_tok_count += len(doc_with_eos)

        file_summary.append(
            {
                "file": path.name,
                "documents": len(raw_docs),
                "tokens": file_tok_count,
                "chars": len(text),
                "chars_per_token": round(len(text) / max(file_tok_count, 1), 3),
            }
        )

    # Flatten token stream and perform a clean 95/5 split.
    flat_tokens = [tok for doc in all_doc_tokens for tok in doc]
    total_tokens = len(flat_tokens)
    if total_tokens < 2:
        raise ValueError("Corpus produced too few tokens to split into train/val shards.")

    # Prefer document-aligned split when enough documents exist so val starts at a clean boundary.
    if len(all_doc_tokens) >= 20:
        target_val = max(1, int(total_tokens * val_ratio))
        acc = 0
        split_doc_idx = len(all_doc_tokens) - 1
        for i in range(len(all_doc_tokens) - 1, 0, -1):
            acc += len(all_doc_tokens[i])
            split_doc_idx = i
            if acc >= target_val:
                break
        train_list = [tok for doc in all_doc_tokens[:split_doc_idx] for tok in doc]
        val_list = [tok for doc in all_doc_tokens[split_doc_idx:] for tok in doc]
        split_mode = "document_boundary"
    else:
        split_idx = max(1, min(total_tokens - 1, int(total_tokens * (1.0 - val_ratio))))
        train_list = flat_tokens[:split_idx]
        val_list = flat_tokens[split_idx:]
        split_mode = "token_offset"

    train_arr = np.asarray(train_list, dtype=dtype)
    val_arr = np.asarray(val_list, dtype=dtype)

    train_path = shard_dir / "train.npy"
    val_path = shard_dir / "val.npy"
    np.save(train_path, train_arr)
    np.save(val_path, val_arr)

    manifest = {
        "dtype": str(dtype.__name__),
        "vocab_size": tokenizer.vocab_size,
        "eos_token_id": eos_id,
        "val_ratio": val_ratio,
        "split_mode": split_mode,
        "total_documents": len(all_doc_tokens),
        "total_tokens": total_tokens,
        "train_tokens": int(train_arr.size),
        "val_tokens": int(val_arr.size),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "files": file_summary,
    }
    manifest_path = shard_dir / "shards_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Shard Generation ===")
    print(f"Dtype       : {manifest['dtype']}")
    print(f"Split mode  : {split_mode} (val_ratio={val_ratio:.2f})")
    print(f"Train tokens: {manifest['train_tokens']:,} -> {train_path}")
    print(f"Val tokens  : {manifest['val_tokens']:,} -> {val_path}")
    print(f"Manifest    : {manifest_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train custom Hindi-English-Hinglish BPE tokenizer.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw_text"), help="Directory containing raw .txt corpus files.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/tokenizer"), help="Output directory for tokenizer.json and metadata.json.")
    parser.add_argument("--vocab-size", type=int, default=16384, help="Target vocabulary size (default 16384 for evolve_100m).")
    parser.add_argument("--min-frequency", type=int, default=2, help="Minimum BPE pair merge frequency.")
    parser.add_argument("--build-shards", action="store_true", help="Pre-tokenize corpus into train.npy and val.npy shards.")
    parser.add_argument("--shard-dir", type=Path, default=Path("data/processed"), help="Output directory for NumPy shards.")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Validation split ratio (default 0.05).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    files = _collect_text_files(args.data_dir)
    print(f"Found {len(files)} corpus file(s) under {args.data_dir}:")
    for f in files:
        print(f"  - {f.name} ({f.stat().st_size:,} bytes)")

    tokenizer = CustomBPETokenizer()
    tokenizer.train(
        files=files,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        save_dir=args.output_dir,
    )
    print(f"\nSaved tokenizer to {args.output_dir} (tokenizer.json + metadata.json)")

    # Reload from disk to confirm persistence works identically.
    reloaded = CustomBPETokenizer.load(args.output_dir)
    ok = _verify_tokenizer(reloaded)

    if args.build_shards:
        build_shards(
            tokenizer=reloaded,
            files=files,
            shard_dir=args.shard_dir,
            val_ratio=args.val_ratio,
        )

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
