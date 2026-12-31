"""Pure-PyTorch monthly LoRA continual trainer for Evolve-LLM."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from config import PathsConfig, get_model_config
from core_engine.model import CustomLLM, apply_lora, get_lora_state_dict, merge_lora


class _JsonlTokenDataset(Dataset):
    """Tokenizes JSONL `{"text": ...}` samples into fixed-length causal LM pairs."""

    def __init__(self, jsonl_path: Path, tokenizer: Any, seq_len: int = 256) -> None:
        self.samples: list[list[int]] = []
        self.pad_id = int(getattr(tokenizer, "pad_token_id", 0))
        self.seq_len = int(seq_len)

        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    text = str(row.get("text", "")).strip()
                except json.JSONDecodeError:
                    continue
                if not text:
                    continue
                ids = tokenizer.encode(text, add_bos=True, add_eos=True)
                if len(ids) < 2:
                    continue
                if len(ids) > self.seq_len + 1:
                    ids = ids[: self.seq_len + 1]
                self.samples.append(ids)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = self.samples[idx]
        inp = ids[:-1]
        tgt = ids[1:]
        pad_needed = self.seq_len - len(inp)
        if pad_needed > 0:
            inp = inp + [self.pad_id] * pad_needed
            tgt = tgt + [-100] * pad_needed
        return (
            torch.tensor(inp, dtype=torch.long),
            torch.tensor(tgt, dtype=torch.long),
        )


def _load_tokenizer(tokenizer_dir: Path) -> Any:
    from core_engine.tokenizer import CustomBPETokenizer  # type: ignore

    return CustomBPETokenizer.load(str(tokenizer_dir))


class MonthlyLoRATrainer:
    """Low-memory continual LoRA trainer using pure PyTorch (zero peft dependency)."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        tokenizer_dir: str | Path | None = None,
        dataset_path: str | Path = "data/retrain/monthly_dataset.jsonl",
        device: Optional[str] = None,
        preset: str = "evolve_100m",
    ) -> None:
        paths = PathsConfig()
        self.paths = paths
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.tokenizer_dir = Path(tokenizer_dir) if tokenizer_dir else paths.tokenizer_dir
        self.dataset_path = Path(dataset_path)
        self.preset = preset
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

    def _load_base_model(self) -> tuple[CustomLLM, dict[str, Any]]:
        if self.checkpoint_path and self.checkpoint_path.exists():
            model, meta = CustomLLM.from_checkpoint(self.checkpoint_path, device=self.device)
            return model, meta

        # Fallback: find newest checkpoint inside data/checkpoints or checkpoints
        for folder in (self.paths.checkpoints_dir, Path("checkpoints")):
            if folder.exists():
                ckpts = sorted(folder.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
                if ckpts:
                    self.checkpoint_path = ckpts[0]
                    return CustomLLM.from_checkpoint(ckpts[0], device=self.device)

        cfg = get_model_config(self.preset)
        model = CustomLLM(cfg).to(self.device)
        return model, {"step": 0, "fresh_init": True}

    def train(
        self,
        epochs: int = 1,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        lr: float = 1e-4,
        batch_size: int = 2,
        seq_len: int = 256,
        max_steps: Optional[int] = None,
        merge: bool = False,
        adapter_out: str | Path = "checkpoints/lora_adapter.pt",
        merged_out: str | Path = "checkpoints/evolve_100m_retrained.pt",
        target_names: tuple[str, ...] = (
            "q_proj", "k_proj", "v_proj", "o_proj", "w_gate", "w_up", "w_down",
        ),
    ) -> dict[str, Any]:
        """Fine-tune only LoRA parameters on `monthly_dataset.jsonl` and save artifacts."""
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.dataset_path}. Run `python -m retraining.dataset_builder` first."
            )

        tokenizer = _load_tokenizer(self.tokenizer_dir)
        model, meta = self._load_base_model()
        effective_seq_len = min(int(seq_len), int(model.config.max_seq_len))

        dataset = _JsonlTokenDataset(self.dataset_path, tokenizer, seq_len=effective_seq_len)
        if len(dataset) == 0:
            raise ValueError(f"Dataset {self.dataset_path} yielded 0 usable tokenized samples.")

        loader = DataLoader(dataset, batch_size=max(1, int(batch_size)), shuffle=True, drop_last=False)

        wrapped_layers = apply_lora(
            model,
            rank=int(rank),
            alpha=float(alpha),
            target_names=target_names,
            dropout=float(dropout),
        )
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        total_params = model.count_parameters(trainable_only=False)
        trainable_count = sum(p.numel() for p in trainable_params)

        optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.01)

        total_planned_steps = epochs * len(loader)
        if max_steps is not None:
            total_planned_steps = min(total_planned_steps, int(max_steps))

        print(
            f"[LoRATrainer] device={self.device} | wrapped={wrapped_layers} layers | "
            f"trainable={trainable_count:,}/{total_params:,} ({100 * trainable_count / max(total_params, 1):.2f}%) | "
            f"samples={len(dataset)} | planned_steps={total_planned_steps}",
            flush=True,
        )

        model.train()
        t0 = time.monotonic()
        global_step = 0
        losses: list[float] = []

        for epoch in range(int(epochs)):
            for input_ids, targets in loader:
                if max_steps is not None and global_step >= max_steps:
                    break
                input_ids = input_ids.to(self.device)
                targets = targets.to(self.device)

                optimizer.zero_grad(set_to_none=True)
                out = model(input_ids, targets=targets)
                loss = out.loss
                if loss is None or not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

                loss_val = float(loss.item())
                losses.append(loss_val)
                global_step += 1

                if global_step == 1 or global_step % 10 == 0 or global_step == total_planned_steps:
                    print(
                        f"  epoch={epoch + 1}/{epochs} step={global_step}/{total_planned_steps} "
                        f"loss={loss_val:.4f} ppl={math.exp(min(loss_val, 20.0)):.2f}",
                        flush=True,
                    )
            if max_steps is not None and global_step >= max_steps:
                break

        elapsed = round(time.monotonic() - t0, 2)
        final_loss = round(losses[-1], 4) if losses else None
        avg_loss = round(sum(losses) / len(losses), 4) if losses else None

        adapter_path = Path(adapter_out)
        adapter_path.parent.mkdir(parents=True, exist_ok=True)
        lora_state = get_lora_state_dict(model)
        torch.save(
            {
                "lora_state_dict": lora_state,
                "rank": int(rank),
                "alpha": float(alpha),
                "target_names": list(target_names),
                "base_checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
                "steps": global_step,
                "final_loss": final_loss,
                "avg_loss": avg_loss,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            adapter_path,
        )

        saved_merged_path: Optional[str] = None
        if merge:
            merged_count = merge_lora(model)
            merged_file = Path(merged_out)
            model.save_checkpoint(
                merged_file,
                step=int(meta.get("step", 0)) + global_step,
                extra={
                    "merged_lora_layers": merged_count,
                    "retrain_steps": global_step,
                    "retrain_final_loss": final_loss,
                    "source_dataset": str(self.dataset_path),
                },
            )
            saved_merged_path = str(merged_file)

        return {
            "device": self.device,
            "base_checkpoint": str(self.checkpoint_path) if self.checkpoint_path else "fresh_init",
            "wrapped_layers": wrapped_layers,
            "trainable_params": trainable_count,
            "total_params": total_params,
            "steps": global_step,
            "avg_loss": avg_loss,
            "final_loss": final_loss,
            "elapsed_sec": elapsed,
            "adapter_path": str(adapter_path),
            "merged_checkpoint": saved_merged_path,
        }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evolve-LLM Monthly LoRA Continual Trainer")
    parser.add_argument("--checkpoint", type=str, default=None, help="Base CustomLLM checkpoint (.pt)")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer directory")
    parser.add_argument("--dataset", type=str, default="data/retrain/monthly_dataset.jsonl")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--merge", action="store_true", help="Merge LoRA into base and save checkpoint")
    parser.add_argument("--adapter-out", type=str, default="checkpoints/lora_adapter.pt")
    parser.add_argument("--merged-out", type=str, default="checkpoints/evolve_100m_retrained.pt")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--preset", type=str, default="evolve_100m")
    args = parser.parse_args(argv)

    trainer = MonthlyLoRATrainer(
        checkpoint_path=args.checkpoint,
        tokenizer_dir=args.tokenizer,
        dataset_path=args.dataset,
        device=args.device,
        preset=args.preset,
    )
    report = trainer.train(
        epochs=args.epochs,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        lr=args.lr,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        max_steps=args.max_steps,
        merge=args.merge,
        adapter_out=args.adapter_out,
        merged_out=args.merged_out,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
