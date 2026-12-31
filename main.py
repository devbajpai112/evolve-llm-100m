"""Interactive CLI chat interface for Evolve-LLM."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import torch

from config import PathsConfig, get_model_config
from core_engine.guardrail import SelfReflectionGuardrail
from core_engine.inference import GenerationConfig, TextGenerator
from core_engine.model import CustomLLM
from memory_engine import LocalVectorStore, MemoryPruner, PersonalityEngine
from retraining.dataset_builder import ContinualDatasetBuilder
from skill_engine import SafeToolExecutor, WebScraper

HELP_TEXT = """
Commands:
  /help             Show this help message
  /memory           Show recent stored memories
  /search <query>   Semantic/lexical vector search in memory DB
  /learn <topic>    Scrape Wikipedia (EN + HI) and learn topic into memory
  /run <code>       Execute safe Python math/data snippet in sandbox
  /prune            Remove duplicates, garbage, and stale low-reward memories
  /stats            Show memory, personality, and model statistics
  /persona          Inspect current evolving personality traits & rules
  /retrain-data     Build replay-buffered monthly LoRA retraining JSONL
  /quit             Exit chat
""".strip()


class _FallbackCharTokenizer:
    """Minimal byte-level fallback tokenizer when CustomBPETokenizer isn't trained yet."""

    vocab_size = 256
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [b for b in text.encode("utf-8", errors="ignore")]
        if add_bos:
            ids = [self.bos_token_id] + ids
        if add_eos:
            ids = ids + [self.eos_token_id]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        filtered = [b for b in ids if 0 <= b < 256 and (not skip_special_tokens or b not in (0, 1, 2))]
        return bytes(filtered).decode("utf-8", errors="ignore")


def _find_latest_checkpoint(explicit_path: Optional[str], paths: PathsConfig) -> Optional[Path]:
    if explicit_path:
        p = Path(explicit_path)
        return p if p.exists() else None
    candidates: list[Path] = []
    for folder in (paths.checkpoints_dir, Path("checkpoints")):
        if folder.exists():
            candidates.extend(folder.glob("*.pt"))
    candidates = [c for c in candidates if "lora_adapter" not in c.name]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _load_tokenizer(tokenizer_dir: Path) -> tuple[Any, bool]:
    try:
        from core_engine.tokenizer import CustomBPETokenizer  # type: ignore

        if tokenizer_dir.exists() and any(tokenizer_dir.iterdir()):
            tok = CustomBPETokenizer.load(str(tokenizer_dir))
            return tok, True
    except Exception:
        pass
    return _FallbackCharTokenizer(), False


def _load_model(
    ckpt_path: Optional[Path],
    preset: str,
    device: str,
    vocab_override: Optional[int] = None,
) -> tuple[CustomLLM, str]:
    if ckpt_path is not None:
        model, meta = CustomLLM.from_checkpoint(ckpt_path, device=device)
        step = meta.get("step", 0)
        return model, f"loaded checkpoint {ckpt_path.name} (step={step})"

    cfg = get_model_config(preset)
    if vocab_override is not None:
        cfg.vocab_size = max(cfg.vocab_size, vocab_override)
    model = CustomLLM(cfg).to(device)
    return model, f"freshly initialized '{preset}' (no checkpoint found yet)"


def run_chat(args: argparse.Namespace) -> int:
    paths = PathsConfig()
    paths.ensure_dirs()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer_dir = Path(args.tokenizer) if args.tokenizer else paths.tokenizer_dir
    tokenizer, has_bpe = _load_tokenizer(tokenizer_dir)

    ckpt_path = _find_latest_checkpoint(args.checkpoint, paths)
    model, model_status = _load_model(ckpt_path, args.preset, device)
    param_m = model.count_parameters() / 1e6

    store = LocalVectorStore(db_path=args.db_path)
    personality = PersonalityEngine()
    guardrail = SelfReflectionGuardrail()
    generator = TextGenerator(model, tokenizer, guardrail=guardrail)
    scraper = WebScraper()
    pruner = MemoryPruner(store)
    executor = SafeToolExecutor()

    stop_ids: list[int] = []
    if hasattr(tokenizer, "special_tokens") and isinstance(tokenizer.special_tokens, dict):
        end_id = tokenizer.special_tokens.get("<|end|>")
        if end_id is not None:
            stop_ids.append(int(end_id))
    if getattr(tokenizer, "eos_token_id", None) is not None:
        stop_ids.append(int(tokenizer.eos_token_id))

    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=1.15,
        stop_token_ids=stop_ids or None,
    )

    print("=" * 64)
    print(f"Evolve-LLM Chat | {personality.name} | {param_m:.2f}M params | device={device}")
    print(f"Model: {model_status}")
    if not has_bpe:
        print(
            "[Notice] Trained BPE tokenizer not found at "
            f"{tokenizer_dir}. Using temporary byte fallback; run tokenizer training script for best quality."
        )
    if ckpt_path is None:
        print(
            "[Notice] Running on untrained weights — responses will look random until "
            "you run pilot/pretraining. Memory, /learn, /search, /run, /prune all work immediately!"
        )
    print(f"Memories loaded: {store.count()} | Type /help for commands.")
    print("=" * 64)

    try:
        while True:
            try:
                user_msg = input("\nYou > ").strip()
            except EOFError:
                print()
                break

            if not user_msg:
                continue

            if user_msg.startswith("/"):
                parts = user_msg.split(maxsplit=1)
                cmd = parts[0].lower()
                arg = parts[1].strip() if len(parts) > 1 else ""

                if cmd in ("/quit", "/exit"):
                    print("Evolve > Alvida! Milte hain agli conversation mein.")
                    break
                elif cmd == "/help":
                    print(HELP_TEXT)
                elif cmd == "/memory":
                    items = store.all_memories(limit=10)
                    if not items:
                        print("No memories stored yet.")
                    else:
                        for i, m in enumerate(items, 1):
                            preview = " ".join(m.text.split())[:140]
                            print(f"  {i}. [{m.role}|{m.source}|r={m.reward:.2f}] {preview}")
                elif cmd == "/search":
                    if not arg:
                        print("Usage: /search <query>")
                    else:
                        hits = store.search(arg, top_k=5)
                        if not hits:
                            print("No matching memories found.")
                        else:
                            for i, m in enumerate(hits, 1):
                                preview = " ".join(m.text.split())[:160]
                                print(f"  {i}. (score={m.score:.3f}, r={m.reward:.2f}) [{m.source}] {preview}")
                elif cmd == "/learn":
                    if not arg:
                        print("Usage: /learn <topic>")
                    else:
                        print(f"Learning '{arg}' from Wikipedia (en + hi)...")
                        added = scraper.learn_topic(arg, store, langs=("en", "hi"))
                        print(f"Added {added} chunk(s) to memory DB (total={store.count()}).")
                elif cmd == "/run":
                    if not arg:
                        print("Usage: /run <python expression or snippet>")
                    else:
                        res = executor.execute(arg)
                        if res["ok"]:
                            print(f"Output: {res['output']}")
                        else:
                            print(f"Blocked/Error: {res['error']}")
                elif cmd == "/prune":
                    report = pruner.prune()
                    print("Prune report:", json.dumps(report, indent=2))
                elif cmd == "/stats":
                    info = {
                        "model_params_millions": round(param_m, 2),
                        "model_status": model_status,
                        "device": device,
                        "memory": store.stats(),
                    }
                    print(json.dumps(info, ensure_ascii=False, indent=2))
                elif cmd == "/persona":
                    print(personality.get_summary())
                    print("Beliefs:")
                    for b in personality.state.get("core_beliefs", []):
                        print(f"  - {b}")
                elif cmd == "/retrain-data":
                    builder = ContinualDatasetBuilder(vector_store=store)
                    report = builder.build()
                    print("Retrain dataset built:", json.dumps(report, ensure_ascii=False, indent=2))
                else:
                    print(f"Unknown command: {cmd}. Type /help for options.")
                continue

            # Standard conversational turn: retrieve -> build context -> generate -> reflect -> remember -> evolve
            memories = store.search(user_msg, top_k=4, min_score=0.05)
            prompt = personality.build_context(user_msg, memories=memories)
            result = generator.generate(prompt, config=gen_cfg)

            guard = result.get("guardrail")
            raw_text = str(result.get("text", "")).strip()
            reply_text = guard.sanitized_text if (guard is not None and guard.sanitized_text) else raw_text
            reward = float(guard.score) if guard is not None else 0.7

            print(f"\nEvolve > {reply_text or '(no output generated)'}")
            if guard is not None and not guard.passed:
                print(f"  [Guardrail: {guard.reflection} | score={guard.score:.2f}]")

            if args.verbose:
                print(
                    f"  [mem={len(memories)} | tok={result['tokens_generated']} | "
                    f"{result['tokens_per_sec']:.1f} tok/s | reward={reward:.2f}]"
                )

            # Persist interaction in episodic memory (guard against saving empty garbage)
            if len(user_msg) >= 3 and len(reply_text) >= 2:
                store.add(
                    text=f"User: {user_msg}\nAssistant: {reply_text}",
                    role="dialogue",
                    source="chat",
                    reward=reward,
                    tags=["chat", "episodic"],
                )
            personality.update_from_interaction(user_msg, reply_text, reward=reward)
    except KeyboardInterrupt:
        print("\nEvolve > Session interrupted. Memory saved safely.")
    finally:
        store.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evolve-LLM Interactive Chat")
    parser.add_argument("--preset", type=str, default="evolve_100m", help="Model preset if no checkpoint exists")
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit model checkpoint (.pt)")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer directory")
    parser.add_argument("--db-path", type=str, default=None, help="SQLite vector memory DB path")
    parser.add_argument("--device", type=str, default=None, help="Compute device (cpu/cuda/mps)")
    parser.add_argument("--max-tokens", type=int, default=160, help="Max new tokens per reply")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--verbose", action="store_true", help="Show timing and retrieval stats")
    return parser


if __name__ == "__main__":
    raise SystemExit(run_chat(build_parser().parse_args()))
