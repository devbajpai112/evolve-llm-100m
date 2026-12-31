---
license: cc-by-nc-sa-4.0
language:
  - en
  - hi
tags:
  - pytorch
  - from-scratch
  - custom-transformer
  - gqa
  - swiglu
  - rope
  - hinglish
  - bilingual
  - chinchilla
  - small-llm
  - research
pipeline_tag: text-generation
library_name: pytorch
---

# Evolve-LLM v1 (100M) — From-Scratch Bilingual (EN / HI / Hinglish) Transformer

**Built 100% from scratch in pure PyTorch at `₹0` compute cost** (free Kaggle `2× Tesla T4` GPUs).

This repository hosts both the **Chinchilla 2B-token base checkpoint** (`evolve_100m_base_2b.pt`) and the **Stage-5 Math/Logic/Code SFT checkpoint** (`evolve_100m_sft5_best.pt`), plus the custom `16,384`-vocab Indic/English ByteLevel BPE tokenizer.

> **Research / Non-Commercial Notice:** While the original PyTorch architecture code is `MIT`-licensed, these **v1 weights** are released under **`CC-BY-NC-SA-4.0`** because Stage 4/5 SFT included Non-Commercial datasets (`allenai/sciq` CC-BY-NC-3.0 and `Sujalvc/hinglish-instruct-dataset` CC-BY-NC-SA-4.0). A strictly commercial-safe, license-verified successor (**Evolve-STEM 110M**) is currently in training.

## Architecture (`100,685,568` Exact Params)
- Decoder-only Transformer written from scratch in pure PyTorch
- `14` layers | `embed_dim=768` | `12` Q heads / `4` KV heads (`GQA 3:1`)
- `SwiGLU` FFN (`2048`) | `RoPE` (`theta=10000`) | `RMSNorm` (`1e-6`)
- `vocab_size=16,384` (tied input/output embeddings) | `max_seq_len=1024`
- Weight precision: `FP32` checkpoints (`~402.8 MB` each)

## Training Summary (`₹0`, Kaggle `2× Tesla T4`)
1. **Base Pretraining (Stages 1–2):** Exact Chinchilla 20:1 (`2,000,027,648` tokens; `55%` `HuggingFaceFW/fineweb-edu` `sample/10BT` + `45%` `ai4bharat/sangraha` `verified/hin`). Final **`val_loss = 2.2369` (PPL `9.36`)**.
2. **Stage 4 Clean SFT:** Fresh from base (`97,917` examples across EN/HI/Hinglish/Python). `sft4_val_loss = 1.6703`.
3. **Stage 5 Math/Science/Code SFT (Active `evolve_100m_sft5_best.pt`):** `106,147` examples (`gsm8k` train, `orca-math`, `sciq`, `ai2_arc`, `Vezora` Python, Stage-4 replay + programmatic arithmetic). Final **`sft5_val_loss = 1.1350` (PPL `3.11`)**.

## Verified Hard Benchmark Results
Source: `hard_benchmark_report.json` (measured locally on CPU):

| Metric | Base 2B (`evolve_100m_base_2b.pt`) | Stage 5 SFT (`evolve_100m_sft5_best.pt`) |
| :--- | ---: | ---: |
| `en_wiki` PPL / BPB | `30.59` / `1.0311` | `41.84` / `1.1255` |
| `hi_wiki` PPL / BPB | `4.26` / `0.5457` | `5.70` / `0.6547` |
| `hinglish_dialogues` PPL / BPB | `78.75` / `1.8743` | `22.14` / `1.3296` |
| `python_code` PPL / BPB | `16.01` / `2.1591` | **`9.84` / `1.7800`** |
| Python Code `pass@1` (`21` unit tests) | — | **`5/5` (`100%`)** |
| Guardrail Red-Team (EN/HI toxic + loops) | — | **`6/6` (`100%`)** |
| Strict Human-Verified QA (`16` Qs) | — | `3/16` (`18.8%`)* |
| RAG Memory Injection | — | `1/2` (`New Delhi` hit) |

*\*The raw script printed `4/16` (`25.0%`) due to a substring false positive on `"The Sun revolves around the Sun"`. Strict manual accuracy is honestly reported as **`3/16`**. Small 100M models should be paired with live retrieval/calculator tools for factual and arithmetic accuracy.*

## Known Limitations
- Hallucinates specific facts & multi-step arithmetic without external tools/RAG (`15+27=45`, `√144=16`, `"capital of India is Pandu"`).
- Best suited as an **educational/research baseline**, Python helper (`reverse_string`, `is_prime`, `factorial`, `is_palindrome`, `find_max` all pass), and custom-LLM-from-scratch reference.
- Not for safety-critical, medical, legal, or commercial production use.

## Quick Usage (with project code)
```python
from core_engine.model import CustomLLM
from core_engine.tokenizer import CustomBPETokenizer

model, meta = CustomLLM.from_checkpoint("evolve_100m_sft5_best.pt", device="cpu")
tokenizer = CustomBPETokenizer.load("tokenizer")
print("Loaded:", model.config.name, model.count_parameters())
```

## Included Files
- `evolve_100m_sft5_best.pt` (`402.8 MB`) — Stage 5 active checkpoint
- `evolve_100m_base_2b.pt` (`402.8 MB`) — Chinchilla 2B base checkpoint
- `tokenizer/tokenizer.json` & `tokenizer/metadata.json` — `16,384` Indic/EN BPE
- `hard_benchmark_report.json` — full reproducible benchmark JSON
