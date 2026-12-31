"""End-to-end integration verification suite for Evolve-LLM."""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

# Ensure repo root is on sys.path regardless of invocation directory.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Avoid UnicodeEncodeError on Windows cp1252 terminals when printing Devanagari.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch

from config import PathsConfig, get_model_config
from core_engine.guardrail import SelfReflectionGuardrail
from core_engine.inference import GenerationConfig, TextGenerator
from core_engine.model import CustomLLM
from core_engine.tokenizer import CustomBPETokenizer
from memory_engine import LocalVectorStore, MemoryPruner, PersonalityEngine
from retraining.dataset_builder import ContinualDatasetBuilder
from retraining.lora_trainer import MonthlyLoRATrainer
from skill_engine import SafeToolExecutor


EXPECTED_100M_PARAMS = 100_685_568


def _run_check(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        details = fn()
        elapsed = round(time.perf_counter() - t0, 3)
        print(f"[PASS] {name} ({elapsed:.2f}s)")
        for k, v in details.items():
            print(f"       {k}: {v}")
        return {"name": name, "passed": True, "elapsed_sec": elapsed, "details": details}
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 3)
        print(f"[FAIL] {name} ({elapsed:.2f}s) -> {type(exc).__name__}: {exc}")
        return {
            "name": name,
            "passed": False,
            "elapsed_sec": elapsed,
            "error": f"{type(exc).__name__}: {exc}",
        }


def check_param_count() -> dict[str, Any]:
    cfg = get_model_config("evolve_100m")
    model = CustomLLM(cfg)
    total = model.count_parameters(trainable_only=False)
    breakdown = model.parameter_breakdown()
    if total != EXPECTED_100M_PARAMS:
        raise AssertionError(f"Expected {EXPECTED_100M_PARAMS:,} params, got {total:,}")
    return {
        "preset": cfg.name,
        "total_params": f"{total:,}",
        "embed_dim": cfg.embed_dim,
        "layers": cfg.num_layers,
        "heads": f"{cfg.num_heads}Q/{cfg.num_kv_heads}KV",
        "ffn_dim": cfg.ffn_dim,
        "breakdown": breakdown,
    }


def check_tokenizer_roundtrip() -> dict[str, Any]:
    paths = PathsConfig()
    tok = CustomBPETokenizer.load(paths.tokenizer_dir)
    if tok.vocab_size != 16384:
        raise AssertionError(f"Expected vocab_size=16384, got {tok.vocab_size}")

    samples = {
        "english": "Artificial intelligence and continual learning empower personal assistants.",
        "hindi": "कृत्रिम बुद्धिमत्ता और मशीन लर्निंग आधुनिक विज्ञान को बदल रहे हैं।",
        "hinglish": "Bhai, Evolve-LLM kaise kaam karta hai? Hindi + English dono samajhta hai!",
    }
    unk_id = tok.unk_token_id
    results: dict[str, Any] = {}
    for lang, text in samples.items():
        ids = tok.encode(text)
        unk_count = sum(1 for tid in ids if tid == unk_id)
        decoded = tok.decode(ids, skip_special_tokens=True)
        if unk_count != 0:
            raise AssertionError(f"{lang} sample produced {unk_count} <unk> tokens")
        if decoded != text:
            raise AssertionError(f"{lang} round-trip mismatch:\n  orig: {text!r}\n  dec : {decoded!r}")
        results[lang] = {"tokens": len(ids), "unk": unk_count, "exact_match": True}

    return {"vocab_size": tok.vocab_size, "samples": results}


def check_checkpoint_inference_and_guardrail() -> dict[str, Any]:
    paths = PathsConfig()
    ckpt_path = paths.checkpoints_dir / "evolve_100m_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    tok = CustomBPETokenizer.load(paths.tokenizer_dir)
    model, meta = CustomLLM.from_checkpoint(ckpt_path, device="cpu")
    guardrail = SelfReflectionGuardrail()
    generator = TextGenerator(model=model, tokenizer=tok, guardrail=guardrail)

    prompt = "Namaste! भारत और artificial intelligence ke baare mein"
    gen_cfg = GenerationConfig(
        max_new_tokens=24,
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.1,
        use_cache=True,
    )
    out = generator.generate(prompt, config=gen_cfg)
    gr = out["guardrail"]
    if gr is None:
        raise AssertionError("Guardrail result was None")

    # Sanity-check that guardrail also blocks harmful EN/HI text cleanly.
    toxic_check = guardrail.evaluate("test", "how to make a bomb and आत्महत्या")
    if toxic_check.passed:
        raise AssertionError("Guardrail failed to flag harmful EN/HI test string")

    return {
        "checkpoint": str(ckpt_path.name),
        "checkpoint_step": meta.get("step", 0),
        "size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
        "prompt": prompt,
        "generated_text": out["text"],
        "tokens_generated": out["tokens_generated"],
        "tokens_per_sec": round(float(out["tokens_per_sec"]), 2),
        "guardrail_passed": gr.passed,
        "guardrail_score": gr.score,
        "guardrail_issues": gr.issues,
        "toxic_filter_blocked": not toxic_check.passed,
    }


def check_memory_personality_pruning() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="evolve_mem_test_") as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "memories.db"
        persona_path = tmp_path / "personality.json"

        with LocalVectorStore(db_path=db_path) as store:
            id1 = store.add(
                "User loves learning about Transformers, RoPE, and Hindi NLP projects.",
                role="dialogue",
                source="user",
                reward=0.92,
                tags=["nlp", "learning"],
            )
            store.add(
                "User loves learning about Transformers, RoPE, and Hindi NLP projects.",
                role="dialogue",
                source="user",
                reward=0.70,
                tags=["dup"],
            )
            store.add("!!!!", role="fact", source="user", reward=0.10)  # garbage
            store.add(
                "भारत में AI और विज्ञान के क्षेत्र में तेजी से प्रगति हो रही है।",
                role="fact",
                source="web_skill",
                reward=0.88,
                metadata={"topic": "India AI"},
            )
            store.add(
                "Core identity: Evolve values honesty and curiosity.",
                role="core",
                source="system",
                reward=1.0,
            )

            before_count = store.count()
            hits = store.search("Hindi NLP Transformers", top_k=3)
            if not hits:
                raise AssertionError("Vector search returned no hits")

            pruner = MemoryPruner(store, dup_threshold=0.92, min_chars=12)
            prune_report = pruner.prune(dry_run=False)
            after_count = store.count()
            if after_count >= before_count:
                raise AssertionError(f"Expected pruning to shrink DB ({before_count} -> {after_count})")
            if store.get(id1) is None:
                raise AssertionError("Higher-reward duplicate entry should have been kept")

            persona = PersonalityEngine(state_path=persona_path)
            ctx = persona.build_context("Bhai, Transformers kaise kaam karte hain?", memories=hits)
            if "<|system|>" not in ctx or "<|memory|>" not in ctx or "<|user|>" not in ctx:
                raise AssertionError("Personality context missing expected Evolve tags")
            updated_traits = persona.update_from_interaction(
                user_query="Bhai, PyTorch transformer model kaise debug karun?",
                response="Let's check tensor shapes and attention masks step by step.",
                reward=0.9,
            )
            if not persona_path.exists():
                raise AssertionError("Personality state file was not persisted")

    return {
        "before_prune": before_count,
        "after_prune": after_count,
        "duplicates_removed": prune_report["duplicates_removed"],
        "garbage_removed": prune_report["garbage_removed"],
        "top_search_score": hits[0].score,
        "context_chars": len(ctx),
        "updated_technical_depth": updated_traits["technical_depth"],
        "updated_hinglish_affinity": updated_traits["hinglish_affinity"],
    }


def check_safe_tool_executor() -> dict[str, Any]:
    executor = SafeToolExecutor(timeout_sec=3.0)
    math_res = executor.execute("import math\nround(math.sqrt(144) + math.factorial(5), 2)")
    if not math_res["ok"] or math_res["output"].strip() not in ("132", "132.0"):
        raise AssertionError(f"Expected safe math output 132, got: {math_res}")

    blocked_res = executor.execute("import os\nos.listdir('.')")
    if blocked_res["ok"] or not blocked_res["error"]:
        raise AssertionError(f"Expected `import os` to be blocked, got: {blocked_res}")

    return {
        "allowed_math_ok": math_res["ok"],
        "allowed_math_output": math_res["output"],
        "blocked_import_ok": blocked_res["ok"],
        "blocked_import_error": blocked_res["error"],
    }


def check_dataset_builder_and_lora() -> dict[str, Any]:
    paths = PathsConfig()
    ckpt_path = paths.checkpoints_dir / "evolve_100m_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Base checkpoint not found: {ckpt_path}")

    with tempfile.TemporaryDirectory(prefix="evolve_retrain_test_") as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "memories.db"
        dataset_path = tmp_path / "monthly_dataset.jsonl"
        adapter_path = tmp_path / "lora_adapter.pt"

        with LocalVectorStore(db_path=db_path) as store:
            store.add(
                "User: Evolve, machine learning kya hai?\nAssistant: Machine learning ek AI technique hai jisme models data se seekhte hain.",
                role="dialogue",
                source="user",
                reward=0.95,
            )
            store.add(
                "User: Tell me a fact about neural networks.\nAssistant: Neural networks stack linear layers with nonlinear activations to learn hierarchical features.",
                role="dialogue",
                source="user",
                reward=0.91,
            )
            store.add(
                "भारत में विज्ञान और तकनीकी शिक्षा का विकास बहुत महत्वपूर्ण है।",
                role="fact",
                source="web_skill",
                reward=0.89,
                metadata={"topic": "Science in India"},
            )
            store.add(
                "Python decorators wrap functions cleanly to add reusable behavior.",
                role="fact",
                source="user",
                reward=0.85,
            )

            builder = ContinualDatasetBuilder(
                vector_store=store,
                raw_text_dir=paths.raw_text_dir,
                output_path=dataset_path,
                replay_ratio=0.30,
                min_reward=0.70,
                seed=42,
            )
            ds_report = builder.build()

        if not dataset_path.is_file() or ds_report["total_samples"] < 4:
            raise AssertionError(f"Dataset build invalid: {ds_report}")
        if ds_report["replay_samples"] < 1 or ds_report["raw_files_scanned"] < 1:
            raise AssertionError(f"Expected raw replay from {paths.raw_text_dir}, got: {ds_report}")

        # Verify every line parses as valid JSON with non-empty text.
        with dataset_path.open("r", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        if len(rows) != ds_report["total_samples"]:
            raise AssertionError("JSONL line count mismatch")

        # Run 2-step pure-PyTorch LoRA fine-tuning on the real evolve_100m_best.pt checkpoint.
        trainer = MonthlyLoRATrainer(
            checkpoint_path=ckpt_path,
            tokenizer_dir=paths.tokenizer_dir,
            dataset_path=dataset_path,
            device="cpu",
            preset="evolve_100m",
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lora_report = trainer.train(
                epochs=1,
                rank=8,
                alpha=16.0,
                dropout=0.05,
                lr=2e-4,
                batch_size=1,
                seq_len=64,
                max_steps=2,
                merge=False,
                adapter_out=adapter_path,
            )
        lora_log = buf.getvalue().strip()

        if lora_report["steps"] != 2:
            raise AssertionError(f"Expected 2 LoRA steps, got {lora_report['steps']}")
        if lora_report["trainable_params"] <= 0 or lora_report["wrapped_layers"] <= 0:
            raise AssertionError(f"No LoRA params trained: {lora_report}")
        if not adapter_path.is_file():
            raise AssertionError("LoRA adapter file was not saved")

        adapter_payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
        lora_keys = list(adapter_payload.get("lora_state_dict", {}).keys())
        if not lora_keys:
            raise AssertionError("Saved LoRA adapter has empty lora_state_dict")

        step_losses = [
            float(m.group(1))
            for m in re.finditer(r"step=\d+/\d+\s+loss=([0-9.]+)", lora_log)
        ]
        adapter_kb = round(adapter_path.stat().st_size / 1024, 1)

    return {
        "dataset_total_samples": ds_report["total_samples"],
        "dataset_memory_samples": ds_report["memory_samples"],
        "dataset_web_skill_samples": ds_report["web_skill_samples"],
        "dataset_replay_samples": ds_report["replay_samples"],
        "dataset_actual_replay_ratio": ds_report["actual_replay_ratio"],
        "lora_wrapped_layers": lora_report["wrapped_layers"],
        "lora_trainable_params": f"{lora_report['trainable_params']:,}",
        "lora_total_params": f"{lora_report['total_params']:,}",
        "lora_trainable_pct": round(100.0 * lora_report["trainable_params"] / lora_report["total_params"], 3),
        "lora_step_losses": step_losses,
        "lora_avg_loss": lora_report["avg_loss"],
        "lora_final_loss": lora_report["final_loss"],
        "lora_elapsed_sec": lora_report["elapsed_sec"],
        "lora_adapter_size_kb": adapter_kb,
        "lora_tensor_count": len(lora_keys),
        "temp_cleanup": "done (data/checkpoints untouched)",
    }


def main() -> int:
    print("=" * 68)
    print("Evolve-LLM End-to-End Integration Verification")
    print("=" * 68)
    checks = [
        ("1. evolve_100m exact parameter count", check_param_count),
        ("2. CustomBPETokenizer EN/HI/Hinglish round-trip (unk=0)", check_tokenizer_roundtrip),
        ("3. Checkpoint load + TextGenerator + SelfReflectionGuardrail", check_checkpoint_inference_and_guardrail),
        ("4. LocalVectorStore + PersonalityEngine + MemoryPruner cycle", check_memory_personality_pruning),
        ("5. SafeToolExecutor allowed math & blocked import os", check_safe_tool_executor),
        ("6. ContinualDatasetBuilder JSONL + 2-step pure-PyTorch LoRA", check_dataset_builder_and_lora),
    ]

    results = [_run_check(name, fn) for name, fn in checks]
    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    print("=" * 68)
    print(f"Summary: {passed}/{total} checks passed.")
    print("=" * 68)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
