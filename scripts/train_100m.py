#!/usr/bin/env python3
"""Pre-training pipeline for Evolve-LLM (default: evolve_100m, ~100.69M params).

Supports both local CPU pilot runs (verifying real loss drop, checkpointing, and
generation on the 100M architecture) and full CUDA GPU pre-training runs with
mixed precision (bf16/fp16), gradient accumulation, cosine LR decay, and resume.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import MODEL_PRESETS, PathsConfig, default_device, get_model_config
from core_engine.inference import GenerationConfig, TextGenerator
from core_engine.model import CustomLLM
from core_engine.tokenizer import CustomBPETokenizer


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    denom = max(1, max_steps - warmup_steps)
    progress = (step - warmup_steps) / denom
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def sample_batch(
    data: np.ndarray,
    batch_size: int,
    seq_len: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random contiguous chunks of length seq_len + 1 and shift x/y."""
    total_tokens = int(data.shape[0])
    needed = seq_len + 1
    if total_tokens <= needed:
        # Wrap safely for tiny smoke datasets
        repeated = np.tile(data, math.ceil((needed + 2) / max(1, total_tokens)))
        data = repeated
        total_tokens = int(data.shape[0])

    starts = np.random.randint(0, total_tokens - needed, size=batch_size)
    chunks = np.stack([data[i : i + needed] for i in starts], axis=0).astype(np.int64)
    tensor = torch.from_numpy(chunks)
    x = tensor[:, :-1].to(device, non_blocking=(device == "cuda"))
    y = tensor[:, 1:].to(device, non_blocking=(device == "cuda"))
    return x, y


@torch.no_grad()
def estimate_loss(
    model: CustomLLM,
    train_data: np.ndarray,
    val_data: np.ndarray,
    batch_size: int,
    seq_len: int,
    eval_steps: int,
    device: str,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.eval()
    results: dict[str, float] = {}
    for split_name, split_data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(max(1, eval_steps)):
            x, y = sample_batch(split_data, batch_size, seq_len, device)
            with torch.amp.autocast(
                device_type="cuda" if device.startswith("cuda") else "cpu",
                enabled=use_amp,
                dtype=amp_dtype,
            ):
                out = model(x, targets=y)
            losses.append(float(out.loss.item()))
        results[split_name] = float(np.mean(losses))
    model.train()
    return results


def parse_args() -> argparse.Namespace:
    paths = PathsConfig()
    parser = argparse.ArgumentParser(description="Pre-train Evolve-LLM CustomLLM from scratch")
    parser.add_argument(
        "--preset",
        type=str,
        default="evolve_100m",
        choices=sorted(MODEL_PRESETS.keys()),
        help="Model architecture preset (default: evolve_100m)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=paths.processed_dir,
        help="Directory containing train.npy and val.npy",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=paths.tokenizer_dir,
        help="Directory containing tokenizer.json and metadata.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=paths.checkpoints_dir,
        help="Directory to save model checkpoints and training logs",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=2)
    parser.add_argument("--save-interval", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--device", type=str, default=default_device())
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sample-prompt",
        type=str,
        default="Artificial intelligence is",
        help="Prompt to generate sample text after training",
    )
    parser.add_argument("--sample-tokens", type=int, default=40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_path = args.data_dir / "train.npy"
    val_path = args.data_dir / "val.npy"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Missing tokenized shards in {args.data_dir}. Run scripts/train_tokenizer.py --build-shards first."
        )

    tokenizer = CustomBPETokenizer.load(args.tokenizer_dir)
    train_data = np.load(train_path, mmap_mode="r")
    val_data = np.load(val_path, mmap_mode="r")

    device = args.device
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA requested but unavailable; falling back to CPU.")
        device = "cpu"
        is_cuda = False

    use_amp = is_cuda and not args.no_amp
    amp_dtype = torch.bfloat16 if (is_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    model_cfg = get_model_config(args.preset)
    if tokenizer.vocab_size != model_cfg.vocab_size:
        print(
            f"[info] Adjusting model vocab_size from {model_cfg.vocab_size} to match tokenizer ({tokenizer.vocab_size})"
        )
        model_cfg.vocab_size = tokenizer.vocab_size
    if args.seq_len > model_cfg.max_seq_len:
        raise ValueError(f"seq_len ({args.seq_len}) exceeds model max_seq_len ({model_cfg.max_seq_len})")

    start_step = 0
    best_val_loss = float("inf")

    if args.resume is not None and args.resume.exists():
        print(f"[info] Resuming from checkpoint: {args.resume}")
        model, ckpt = CustomLLM.from_checkpoint(args.resume, device=device)
        start_step = int(ckpt.get("step", 0))
        extra = ckpt.get("extra", {}) or {}
        best_val_loss = float(extra.get("best_val_loss", best_val_loss))
        optimizer = model.configure_optimizers(
            weight_decay=args.weight_decay,
            lr=args.lr,
            betas=(0.9, 0.95),
            device_type="cuda" if is_cuda else "cpu",
        )
        if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    else:
        model = CustomLLM(model_cfg).to(device)
        optimizer = model.configure_optimizers(
            weight_decay=args.weight_decay,
            lr=args.lr,
            betas=(0.9, 0.95),
            device_type="cuda" if is_cuda else "cpu",
        )

    model.gradient_checkpointing = args.gradient_checkpointing

    total_params = model.count_parameters(trainable_only=False)
    trainable_params = model.count_parameters(trainable_only=True)
    breakdown = model.parameter_breakdown()
    print("=" * 68)
    print(f"Evolve-LLM Pre-Training | Preset: {args.preset} | Device: {device}")
    print(f"Total params: {total_params:,} ({total_params / 1e6:.4f}M) | Trainable: {trainable_params:,}")
    print(f"Breakdown: {json.dumps(breakdown)}")
    print(
        f"Data: train={len(train_data):,} tokens | val={len(val_data):,} tokens | "
        f"seq_len={args.seq_len} | bs={args.batch_size}x{args.grad_accum_steps}"
    )
    print(f"Steps: {start_step} -> {args.max_steps} | AMP: {use_amp} ({amp_dtype if use_amp else 'fp32'})")
    print("=" * 68)

    history: list[dict] = []
    log_path = args.out_dir / f"{args.preset}_training_log.json"
    latest_path = args.out_dir / f"{args.preset}_latest.pt"
    best_path = args.out_dir / f"{args.preset}_best.pt"

    tokens_per_step = args.batch_size * args.grad_accum_steps * args.seq_len
    t_start = time.perf_counter()

    model.train()
    for step in range(start_step, args.max_steps):
        step_t0 = time.perf_counter()
        lr = get_lr(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(args.grad_accum_steps):
            x, y = sample_batch(train_data, args.batch_size, args.seq_len, device)
            with torch.amp.autocast(
                device_type="cuda" if is_cuda else "cpu",
                enabled=use_amp,
                dtype=amp_dtype,
            ):
                out = model(x, targets=y)
                loss = out.loss / args.grad_accum_steps

            accum_loss += float(loss.item())
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        step_dt = time.perf_counter() - step_t0
        tok_s = tokens_per_step / max(step_dt, 1e-6)
        current_step = step + 1

        record: dict = {
            "step": current_step,
            "train_loss": round(accum_loss, 5),
            "lr": round(lr, 8),
            "grad_norm": round(grad_norm, 5),
            "step_sec": round(step_dt, 3),
            "tokens_per_sec": round(tok_s, 1),
        }

        if current_step == 1 or current_step % args.log_interval == 0 or current_step == args.max_steps:
            print(
                f"step {current_step:4d}/{args.max_steps} | "
                f"loss {accum_loss:.4f} | lr {lr:.2e} | gnorm {grad_norm:.3f} | "
                f"{tok_s:.1f} tok/s ({step_dt:.2f}s)"
            )

        if current_step % args.eval_interval == 0 or current_step == args.max_steps:
            eval_res = estimate_loss(
                model,
                train_data,
                val_data,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                eval_steps=args.eval_steps,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            record["eval_train_loss"] = round(eval_res["train"], 5)
            record["eval_val_loss"] = round(eval_res["val"], 5)
            print(
                f"  -> [eval] step {current_step}: train_loss={eval_res['train']:.4f}, "
                f"val_loss={eval_res['val']:.4f}"
            )
            if eval_res["val"] < best_val_loss:
                best_val_loss = eval_res["val"]
                model.save_checkpoint(
                    best_path,
                    optimizer=None,
                    step=current_step,
                    extra={
                        "preset": args.preset,
                        "total_params": total_params,
                        "best_val_loss": best_val_loss,
                    },
                )
                print(f"  -> [save] New best checkpoint saved: {best_path}")

        history.append(record)

        if current_step % args.save_interval == 0 or current_step == args.max_steps:
            model.save_checkpoint(
                latest_path,
                optimizer=optimizer,
                step=current_step,
                extra={
                    "preset": args.preset,
                    "total_params": total_params,
                    "best_val_loss": best_val_loss,
                    "tokens_seen": current_step * tokens_per_step,
                },
            )
            print(f"  -> [save] Latest checkpoint saved: {latest_path}")

    total_elapsed = time.perf_counter() - t_start
    summary = {
        "preset": args.preset,
        "device": device,
        "total_params": total_params,
        "parameter_breakdown": breakdown,
        "train_tokens": int(len(train_data)),
        "val_tokens": int(len(val_data)),
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "max_steps": args.max_steps,
        "total_elapsed_sec": round(total_elapsed, 2),
        "initial_loss": history[0]["train_loss"] if history else None,
        "final_loss": history[-1]["train_loss"] if history else None,
        "best_val_loss": round(best_val_loss, 5) if math.isfinite(best_val_loss) else None,
        "history": history,
    }
    log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[done] Training log written to {log_path} (total {total_elapsed:.1f}s)")

    if args.sample_tokens > 0:
        print("\n[sample] Generating sample text from trained checkpoint:")
        gen = TextGenerator(model, tokenizer)
        sample_out = gen.generate(
            args.sample_prompt,
            GenerationConfig(max_new_tokens=args.sample_tokens, temperature=0.8, top_k=40, top_p=0.9),
        )
        print(f"Prompt: {args.sample_prompt}")
        print(f"Output: {sample_out['text']}")
        print(f"Speed : {sample_out['tokens_per_sec']:.1f} tok/s ({sample_out['tokens_generated']} tokens)")


if __name__ == "__main__":
    main()
