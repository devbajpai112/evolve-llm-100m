# Evolve-LLM (`evolve-llm-100m`)

**[Hindi / Hinglish README](README_HI.md)** · **[Hugging Face Weights](https://huggingface.co/dev126/evolve-llm-100m-v1)**

![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-blue.svg)
![Weights: CC-BY-NC-SA-4.0](https://img.shields.io/badge/Weights-CC--BY--NC--SA--4.0-orange.svg)
![Python: 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)
![PyTorch: >=2.1.0](https://img.shields.io/badge/PyTorch-%3E%3D2.1.0-EE4C2C.svg)

A **100.69M-parameter decoder-only Transformer** built from scratch in pure PyTorch and trained to **2B English/Hindi tokens** on free Kaggle `2× Tesla T4` GPUs, paired with a lightweight local agentic stack (persistent SQLite vector memory, live Wikipedia RAG, AST-validated Python tool sandbox, evolving personality engine, and pure-PyTorch LoRA retraining).

---

## Architecture Overview

```mermaid
flowchart LR
    U[User Query] --> M[LocalVectorStore<br/>SQLite + NumPy 384d]
    M --> P[PersonalityEngine<br/>Evolving Traits & Rules]
    U --> P
    P --> G[CustomLLM 100.69M<br/>GQA + RoPE + SwiGLU]
    G --> R[SelfReflectionGuardrail<br/>EN/HI Safety & Anti-Repeat]
    R --> O[Reply]
    R --> M
    W[WebScraper<br/>EN/HI Wikipedia] --> M
    M --> D[ContinualDatasetBuilder<br/>70% Memory + 30% Replay]
    D --> L[MonthlyLoRATrainer<br/>Pure-PyTorch LoRA]
    L --> G
```

### Base Pre-trained Model vs. Agentic Stack

| Layer | What Is Actually Shipped |
|---|---|
| **Base Pre-trained Model** (`evolve_100m_base_2b.pt` on HF) | `100.69M` custom Transformer pre-trained on **2.0B EN/HI tokens** (`55%` FineWeb-Edu, `45%` Sangraha Hindi; `val_loss=2.2369`, PPL `~9.36`). **EN/HI only** — no Hinglish pre-training stream. |
| **Stage-5 SFT Checkpoint** (`evolve_100m_sft5_best.pt` on HF) | Full fine-tuned checkpoint (not a LoRA adapter) trained on EN/HI/Hinglish/Python/Math/SciQ (`sft5_val_loss=1.1350`, Python `pass@1 = 5/5`, strict QA `3/16`, `CC-BY-NC-SA-4.0` research notice). |
| **Agentic Stack** (this repo) | Zero-bloat local runtime: SQLite + NumPy 384d vector store, `PersonalityEngine`, SSRF-guarded EN/HI Wikipedia `WebScraper`, AST-validated `SafeToolExecutor`, `SelfReflectionGuardrail`, `AutoSkillUpdater`, `ContinualDatasetBuilder`, pure-PyTorch `MonthlyLoRATrainer`, CLI (`main.py`), and local web studio (`web_app.py`). |

> **Honest Hinglish & Capability Note:** There is **no standalone Hinglish LoRA adapter** in `release_v1_100m/`. The **base pre-trained model** was trained strictly on English and Hindi streams and produces noisy output on Hinglish prompts until continued pre-training or SFT is applied.

---

## Model Spec (`evolve_100m`)

| Hyperparameter | Value |
|---|---|
| Total Parameters | **`100,685,568`** (~100.69M, tied embeddings) |
| Vocab Size | `16,384` (custom ByteLevel BPE) |
| Embedding Dim (`embed_dim`) | `768` |
| Transformer Layers | `14` |
| Attention Heads (`num_heads`) | `12` |
| KV Heads (`num_kv_heads`, GQA 3:1) | `4` |
| Head Dim | `64` |
| FFN Dim (SwiGLU) | `2,048` |
| Max Sequence Length | `1,024` |
| Normalization | `RMSNorm` (`eps=1e-6`) |
| Position Encoding | `RoPE` (`theta=10000.0`) |

---

## 2B-Token Pre-training Results (Kaggle 2× Tesla T4, 15.6 GB VRAM)

| Stage | Steps | Tokens | Wall-Clock Time | Batch / Compile | VRAM | Steady Throughput (MFU) | `val_loss` (PPL) |
|---|---:|---:|---:|---|---:|---|---|
| **Stage 1** (stopped at 10.5h cap) | `1–7,255` | `950,927,360` | `10.50h` (`37,814.2s`) | `micro_bs=4`, `grad_accum=16`, no compile | `5.6 GB` | `~26.3k–27.3k tok/s` (`~12.3%–12.6%`) | `4.0768` (step 250) → `2.3740` (step 7,250, PPL `~10.74`) |
| **Stage 2** (completed target) | `7,255–15,259` | `2,000,027,648` total (`+1,049.1M`) | `8.39h` (`30,206.1s`) | `micro_bs=8`, `grad_accum=8`, `--compile`, `save_interval=250` | `6.6 GB` | `~36.6k–39.3k tok/s` (`~17.0%–18.3%`; peak `44,218 tok/s` / `20.5%` at step 11,550) | final best **`2.2369`** (step 15,259, PPL **`~9.36`**) |
| **Combined** | **`15,259`** | **`2,000,027,648`** | **`~18.89h` (`68,020.3s`)** | effective global batch **`131,072` tok/step** | `6.6 GB` max | — | **`2.2369` (PPL `~9.36`)** |

**Common run config:** `AMP=torch.float16` (`sm=7.x`), `lr=6e-4 → 6e-5` (cosine), `warmup_steps=400`, `weight_decay=0.1`, `en_ratio=0.55`, held-out `val.npy` (`1,004,048` tokens: `503,040` EN / `501,008` HI).

---

## Folder Structure

```text
evolve-llm-100m/
├── config.py                    # Central dataclasses (ModelConfig, TrainConfig, PathsConfig, etc.)
├── requirements.txt
├── LICENSE                      # MIT (source code only; HF weights carry CC-BY-NC-SA-4.0)
├── main.py                      # Interactive CLI chat (/learn, /search, /run, /prune, /retrain-data)
├── web_app.py                   # Zero-dependency local web chat studio (SSE + Wiki RAG)
├── core_engine/
│   ├── model.py                 # CustomLLM (GQA+RoPE+SwiGLU) + pure-PyTorch LoRA helpers
│   ├── muon.py                  # Pure-PyTorch Muon + AdamW hybrid optimizer
│   ├── tokenizer.py             # CustomBPETokenizer (EN + HI + Hinglish special tokens)
│   ├── inference.py             # TextGenerator (KV-cache, top-k/top-p, streaming)
│   └── guardrail.py             # SelfReflectionGuardrail (EN/HI safety & repetition check)
├── data/
│   ├── tokenizer/               # Active 16,384-vocab tokenizer.json + metadata.json
│   └── checkpoints/             # hard_benchmark_report.json (.pt weights are gitignored)
├── memory_engine/
│   ├── vector_store.py          # SQLite + NumPy 384d signed-hash vector store
│   ├── personality.py           # Persistent traits, rules, user profile & prompt builder
│   └── memory_pruning.py        # Garbage, stale low-reward & near-duplicate pruning
├── release_v1_100m/             # HF Model Card (MODEL_CARD_HF.md), uploader & publish guide
├── retraining/
│   ├── dataset_builder.py       # 70% high-reward memory + 30% raw_text replay JSONL builder
│   └── lora_trainer.py          # Pure-PyTorch monthly LoRA trainer & optional weight merge
├── scripts/
│   ├── collect_data.py          # Seed bilingual Wikipedia + dialogue collector
│   ├── train_tokenizer.py       # BPE tokenizer & uint16 shard builder
│   ├── train_100m.py            # Local CPU/GPU pilot pre-training script
│   ├── kaggle_train_100m.py     # Kaggle helper entry point
│   ├── hard_benchmark.py        # PPL/BPB, QA, Python pass@1, RAG & guardrail benchmark
│   └── verify_all.py            # End-to-end verification suite
├── skill_engine/
│   ├── web_scraper.py           # SSRF-guarded requests + stdlib html.parser Wikipedia scraper
│   ├── tool_executor.py         # AST-validated safe Python sandbox with step/time limits
│   └── auto_updater.py          # Scheduled / one-shot autonomous learning & pruning daemon
└── web/
    └── index.html               # Single-page local web UI
```

---

## Quickstart

### 1. Install Dependencies
Core runtime uses `torch`, `numpy`, `requests`, `tokenizers`, and Python stdlib (`sqlite3`, `html.parser`, `ast`) — no `chromadb`, `faiss`, `bs4`, `peft`, or `playwright` required.

```bash
pip install -r requirements.txt
pip install requests tokenizers
```
*(Note: `requirements.txt` currently omits `requests` and `tokenizers`, while listing `pydantic`, `PyYAML`, `safetensors`, and `regex` which are not imported by the core runtime. `scipy` is not used anywhere.)*

### 2. Download Weights (Optional) or Run Pilot Training
Pre-trained weights (`evolve_100m_base_2b.pt` and `evolve_100m_sft5_best.pt`) live on [Hugging Face](https://huggingface.co/dev126/evolve-llm-100m-v1). Place your chosen `.pt` file inside `data/checkpoints/` (auto-detected by `main.py` and `web_app.py`).

To run a local pilot from scratch instead:
```bash
python scripts/collect_data.py
python scripts/train_tokenizer.py
python scripts/train_100m.py --preset evolve_100m --max-steps 200
```
*(Use `--preset tiny_10m` for a fast CPU smoke test. Default checkpoint output directory: `data/checkpoints/`.)*

### 3. Interactive CLI & Web Studio
```bash
python main.py --verbose
# Or launch the local web studio:
python web_app.py
```
CLI slash commands: `/learn <topic>`, `/search <query>`, `/run <python>`, `/prune`, `/persona`, `/retrain-data`, `/stats`, `/memory`, `/quit`.

### 4. Autonomous Topic Learner (`skill_engine.auto_updater`)
```bash
python -m skill_engine.auto_updater --once
# Custom topics (real CLI flag: --topics):
python -m skill_engine.auto_updater --once --topics "ISRO" "Machine learning" "Bhagavad Gita"
```
Writes run summaries to `data/memory_db/learning_log.json`.

### 5. Continual Dataset & Monthly LoRA Retraining
```bash
python -c "from retraining import ContinualDatasetBuilder; import json; print(json.dumps(ContinualDatasetBuilder().build(), indent=2))"

python -m retraining.lora_trainer \
  --checkpoint data/checkpoints/evolve_100m_best.pt \
  --epochs 1 --rank 8 --lr 1e-4 --max-steps 100 --merge \
  --adapter-out data/checkpoints/lora_adapter.pt \
  --merged-out data/checkpoints/evolve_100m_retrained.pt
```
*(Note: Without `--adapter-out` / `--merged-out`, `retraining/lora_trainer.py` defaults to `checkpoints/lora_adapter.pt` and `checkpoints/evolve_100m_retrained.pt`; `main.py` checks `data/checkpoints/` first and falls back to `checkpoints/`.)*

---

## Kaggle / T4 Pre-training Guide

Verified winning settings on **Kaggle 2× Tesla T4 (`sm_75`, 15.6 GB VRAM each)**:

- Launch with `torchrun --standalone --nproc_per_node=2` and **`--compile`**
- Use **`fp16` only** (`torch.float16` + `GradScaler`, FP32 loss) — Tesla T4 (`sm_75`) lacks native `bf16` tensor cores, so software `bf16` hurts throughput sharply
- `micro_bs=8`, `grad_accum=8`, `seq_len=1024` (effective global batch `131,072` tok/step, VRAM `6.6 GB`)
- `lr=6e-4 → 6e-5` (cosine), `warmup_steps=400`, `weight_decay=0.1`, `save_interval=250` (or `500`)

---

## Honest Limitations & Inference Notes

- **Tokenizer Fertility (`vocab_size=16,384`, trained on `~104.9 MB` EN + `~104.9 MB` HI):**
  - English: **`5.38 chars/tok`**
  - Hindi: **`1.53 chars/tok`**
  - Hinglish: **`2.97 chars/tok`**
  - Hindi requires **~3.5× more tokens per character** than English, so a `0.55` EN/HI token ratio heavily favors English character volume.
- **Decoding / Sampling:** On the base model, greedy decoding shows repetition. Use sampling: `temperature=0.7`, `top_p=0.9`, `repetition_penalty=1.15`.
- **Hinglish Behavior:** Because the 2B base pre-training streams were EN/HI only, base-model Hinglish prompts produce noisy output until continued pre-training / SFT is applied.
- **Stage 2 Shard-Resume Caveat:** Audit of the Kaggle pre-training script (`train_chinchilla_100m.py`, kept locally outside GitHub) verified that `stream_states` only increments `en_idx` / `hi_idx` **after an entire parquet shard finishes**, with no intra-shard row offset. Stage 2 correctly resumed model weights, optimizer state, scaler, `step=7,255`, `tokens_seen=950,927,360`, and the LR curve, **but restarted downloading and reading shard `0` (`000_00000.parquet`, `001_00000.parquet`, `data-0.parquet`, `data-1.parquet`) from `ep=0 idx=0` row 0**.
- **License Separation:** Source code in this repository is **`MIT`** (`LICENSE`). Model weights hosted separately on Hugging Face are **`CC-BY-NC-SA-4.0`** (non-commercial research notice due to upstream Stage 4/5 SFT datasets).
