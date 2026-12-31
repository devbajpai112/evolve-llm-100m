"""Continual learning dataset builder with anti-forgetting raw-text replay."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Optional

from memory_engine.vector_store import LocalVectorStore, MemoryItem


def _default_raw_text_dir() -> Path:
    try:
        from config import PathsConfig  # type: ignore

        return PathsConfig().raw_text_dir
    except Exception:
        return Path("data/raw_text")


def _default_output_path() -> Path:
    return Path("data/retrain/monthly_dataset.jsonl")


def _format_memory_sample(item: MemoryItem) -> dict[str, Any]:
    """Convert a MemoryItem into chat/instruction JSONL text matching Evolve-LLM tags."""
    text = item.text.strip()
    if "<|user|>" in text and "<|assistant|>" in text:
        formatted = text
    elif item.role == "dialogue" and "User:" in text and "Assistant:" in text:
        user_part, _, assistant_part = text.partition("Assistant:")
        user_clean = user_part.replace("User:", "").strip()
        asst_clean = assistant_part.strip()
        formatted = f"<|user|>\n{user_clean}\n<|assistant|>\n{asst_clean}"
    elif item.source == "web_skill":
        topic = item.metadata.get("topic") or item.metadata.get("title") or "general knowledge"
        formatted = (
            f"<|system|>\nYou are Evolve, a curious and accurate multilingual AI companion.\n"
            f"<|user|>\nTell me about {topic}.\n"
            f"<|assistant|>\n{text}"
        )
    else:
        formatted = (
            f"<|system|>\nYou are Evolve, an evolving AI companion.\n"
            f"<|memory|>\n{text}\n"
            f"<|assistant|>\n{text}"
        )

    return {
        "text": formatted,
        "source": item.source,
        "role": item.role,
        "reward": round(float(item.reward), 4),
    }


def _sample_raw_chunks(
    raw_dir: Path,
    count: int,
    chunk_chars: int = 600,
    rng: Optional[random.Random] = None,
) -> tuple[list[dict[str, Any]], int]:
    """Sample random contiguous passages from `data/raw_text/*.txt` for replay."""
    if count <= 0 or not raw_dir.exists():
        return [], 0

    files = sorted(raw_dir.glob("*.txt"))
    if not files:
        return [], 0

    picker = rng or random.Random(42)
    readable: list[tuple[Path, str]] = []
    for path in files:
        try:
            content = path.read_text(encoding="utf-8", errors="ignore").strip()
            if len(content) >= 60:
                readable.append((path, content))
        except Exception:
            continue

    if not readable:
        return [], len(files)

    samples: list[dict[str, Any]] = []
    for _ in range(count):
        path, content = picker.choice(readable)
        if len(content) <= chunk_chars:
            chunk = content
        else:
            start = picker.randint(0, len(content) - chunk_chars)
            chunk = content[start : start + chunk_chars].strip()
        if chunk:
            samples.append(
                {
                    "text": chunk,
                    "source": "replay",
                    "role": "pretrain_replay",
                    "reward": 1.0,
                    "file": path.name,
                }
            )
    return samples, len(files)


class ContinualDatasetBuilder:
    """Builds monthly continual-finetuning JSONL mixing high-reward memories + raw replay."""

    def __init__(
        self,
        vector_store: Optional[LocalVectorStore] = None,
        raw_text_dir: str | Path | None = None,
        output_path: str | Path | None = None,
        replay_ratio: float = 0.30,
        min_reward: float = 0.70,
        max_memory_samples: int = 2000,
        seed: int = 42,
    ) -> None:
        self.store = vector_store or LocalVectorStore()
        self.raw_text_dir = Path(raw_text_dir) if raw_text_dir is not None else _default_raw_text_dir()
        self.output_path = Path(output_path) if output_path is not None else _default_output_path()
        self.replay_ratio = max(0.0, min(0.9, float(replay_ratio)))
        self.min_reward = float(min_reward)
        self.max_memory_samples = int(max_memory_samples)
        self.seed = int(seed)

    def build(self) -> dict[str, Any]:
        """Extract high-reward memories & web facts, mix replay chunks, and save JSONL."""
        rng = random.Random(self.seed)

        high_reward_items = self.store.get_high_reward(
            min_reward=self.min_reward,
            limit=self.max_memory_samples,
        )

        # Deduplicate exact text while preserving priority ordering
        seen_texts: set[str] = set()
        selected_items: list[MemoryItem] = []
        for item in high_reward_items:
            norm = " ".join(item.text.lower().split())
            if norm and norm not in seen_texts:
                seen_texts.add(norm)
                selected_items.append(item)

        memory_samples: list[dict[str, Any]] = []
        web_skill_count = 0
        for item in selected_items:
            sample = _format_memory_sample(item)
            if item.source == "web_skill":
                web_skill_count += 1
            memory_samples.append(sample)

        # Target replay_ratio of the final dataset (e.g., 30% replay, 70% new memory)
        n_mem = len(memory_samples)
        if n_mem > 0 and self.replay_ratio > 0.0:
            n_replay = max(1, round(n_mem * (self.replay_ratio / (1.0 - self.replay_ratio))))
        elif n_mem == 0 and self.replay_ratio > 0.0:
            n_replay = 20
        else:
            n_replay = 0

        replay_samples, raw_files_scanned = _sample_raw_chunks(
            self.raw_text_dir, count=n_replay, chunk_chars=600, rng=rng
        )

        all_samples = memory_samples + replay_samples
        rng.shuffle(all_samples)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as fh:
            for row in all_samples:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        total = len(all_samples)
        actual_replay_ratio = round(len(replay_samples) / total, 4) if total > 0 else 0.0
        return {
            "output_path": str(self.output_path),
            "total_samples": total,
            "memory_samples": n_mem - web_skill_count,
            "web_skill_samples": web_skill_count,
            "replay_samples": len(replay_samples),
            "target_replay_ratio": self.replay_ratio,
            "actual_replay_ratio": actual_replay_ratio,
            "raw_files_scanned": raw_files_scanned,
            "min_reward": self.min_reward,
        }
