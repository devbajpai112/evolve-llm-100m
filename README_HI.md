[English README](README.md) | **Hindi / Hinglish README** | [Hugging Face Weights](https://huggingface.co/dev126/evolve-llm-100m-v1)

# Evolve-LLM (~100M Self-Evolving Bilingual AI)

Evolve-LLM ek **from-scratch, lightweight** continual learning AI project hai jo English aur Hindi (Devanagari) base pre-training ke saath aata hai. Yeh sirf ek static Transformer nahi hai — iske saath persistent **multilingual vector memory**, **dynamic personality engine**, **autonomous Wikipedia skill learner**, **AST-validated Python tool sandbox**, aur **pure-PyTorch LoRA monthly retraining pipeline** built-in hai.

> **Zero Heavy Framework Bloat:** `chromadb`, `faiss`, `bs4`, `peft`, ya `playwright` ki zaroorat nahi hai. Core runtime `torch`, `numpy`, `requests`, `tokenizers`, aur Python stdlib (`sqlite3`, `html.parser`, `ast`) par seedha Windows/Linux/Colab mein chalta hai. *(Note: `requirements.txt` mein abhi `requests` aur `tokenizers` alag se add karna recommended hai — dekhein audit summary.)*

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

### 100M Parameter Model Spec (`evolve_100m`)

| Hyperparameter | Value |
|---|---|
| Total Parameters | **`100,685,568`** (~100.69M, tied embeddings) |
| Vocab Size | `16,384` (custom BPE) |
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

## Folder Structure

```text
evolve-llm-100m/
├── config.py                    # Central dataclasses (ModelConfig, TrainConfig, PathsConfig, etc.)
├── requirements.txt
├── LICENSE                      # MIT (source code only; weights are CC-BY-NC-SA-4.0 on HF)
├── main.py                      # Interactive CLI chat (/learn, /search, /prune, /run, /retrain-data)
├── web_app.py                   # Local zero-dep web chat studio
├── core_engine/
│   ├── model.py                 # CustomLLM (GQA+RoPE+SwiGLU) + pure-PyTorch LoRA helpers
│   ├── muon.py                  # Pure-PyTorch Muon + AdamW hybrid optimizer (for v2/future)
│   ├── tokenizer.py             # CustomBPETokenizer (EN + HI + Hinglish special tokens)
│   ├── inference.py             # TextGenerator (KV-cache, top-k/top-p, streaming)
│   └── guardrail.py             # SelfReflectionGuardrail (EN/HI safety & repetition check)
├── data/
│   ├── tokenizer/               # Active 16,384-vocab tokenizer.json + metadata.json
│   └── checkpoints/             # hard_benchmark_report.json (local .pt weights gitignored)
├── memory_engine/
│   ├── vector_store.py          # Zero-dep SQLite + NumPy multilingual cosine vector store
│   ├── personality.py           # Persistent traits, ethics, user profile, prompt builder
│   └── memory_pruning.py        # Garbage, stale low-reward, and near-duplicate pruning
├── release_v1_100m/             # Hugging Face Model Card, uploader script & publish guide
├── retraining/
│   ├── dataset_builder.py       # High-reward memory + 30% raw-text replay JSONL builder
│   └── lora_trainer.py          # Pure-PyTorch monthly LoRA trainer & optional weight merge
├── scripts/                     # Data collection, tokenizer, pilot training & benchmark scripts
├── skill_engine/
│   ├── web_scraper.py           # SSRF-guarded requests + stdlib html.parser scraper
│   ├── tool_executor.py         # AST-validated safe Python sandbox with step/time limits
│   └── auto_updater.py          # Scheduled/one-shot autonomous learning + pruning job
└── web/                         # Single-page chat UI (index.html)
```

---

## Quickstart Commands

### 1. Install Dependencies
```bash
pip install -r requirements.txt
pip install requests tokenizers
```

### 2. Collect Data & Train Tokenizer
```bash
python scripts/collect_data.py
python scripts/train_tokenizer.py
```

### 3. Train 100M Pilot Run (CPU/GPU smoke test)
```bash
python scripts/train_100m.py --preset evolve_100m --max-steps 200
```
*(Fast check ke liye `--preset tiny_10m` bhi use kar sakte hain. Default output directory: `data/checkpoints/`.)*

### 4. Run Interactive Chat
```bash
python main.py --verbose
```
Chat ke andar useful slash commands:
- `/learn Quantum computing` — English + Hindi Wikipedia scrape karke vector DB mein store karta hai
- `/search quantum` — stored memories mein cosine similarity search
- `/run math.sqrt(144) + 5` — safe Python sandbox mein calculation
- `/prune` — garbage, stale aur duplicate memories clean karta hai
- `/persona` — evolving personality traits inspect karein
- `/retrain-data` — monthly LoRA retraining JSONL banata hai (`data/retrain/monthly_dataset.jsonl`)
- `/stats` — memory, model params aur DB size

### 5. Autonomous Night Skill Update
```bash
python -m skill_engine.auto_updater --once
# Custom topics:
python -m skill_engine.auto_updater --once --topics "ISRO" "Machine learning" "Bhagavad Gita"
```
Report `data/memory_db/learning_log.json` mein save hoti hai.

### 6. Build Continual Dataset & Run Monthly LoRA Retraining
```bash
# Step A: High-reward memories + web facts + 30% raw_text replay mix
python -c "from retraining import ContinualDatasetBuilder; import json; print(json.dumps(ContinualDatasetBuilder().build(), indent=2))"

# Step B: Train LoRA adapter only (low memory, fast even on CPU/T4!)
python -m retraining.lora_trainer --epochs 1 --rank 8 --lr 1e-4 --max-steps 100 --merge
```
Default outputs (`retraining/lora_trainer.py`):
- Adapter: `checkpoints/lora_adapter.pt`
- Merged checkpoint (when `--merge` is passed): `checkpoints/evolve_100m_retrained.pt`
*(Pass `--adapter-out data/checkpoints/lora_adapter.pt --merged-out data/checkpoints/evolve_100m_retrained.pt` agar aap `data/checkpoints/` mein hi rakhna chahein.)*

---

## Weights, Hinglish & Limitations (Honest Note)

- Hugging Face (`https://huggingface.co/dev126/evolve-llm-100m-v1`) par **2 full checkpoints** hain — koi alag Hinglish LoRA adapter nahi hai:
  - `evolve_100m_base_2b.pt`: **2B EN/HI base pre-trained checkpoint** (`val_loss=2.2369`, PPL `~9.36`). Isme Hinglish stream nahi tha, isliye base model Hinglish prompts par noisy output deta hai.
  - `evolve_100m_sft5_best.pt`: **full Stage-5 SFT checkpoint** (`Python pass@1 = 5/5`, strict QA `3/16`, `CC-BY-NC-SA-4.0` research notice).
- **Sampling tip:** Base model par greedy decoding repetition dikhati hai; `temperature=0.7`, `top_p=0.9`, `repetition_penalty=1.15` use karein.
- **Tokenizer fertility:** EN `5.38 chars/tok`, HI `1.53 chars/tok`, Hinglish `2.97 chars/tok` (Hindi ko EN se ~3.5× zyada tokens per character lagte hain).

---

## Colab / Kaggle T4 GPU Pretraining Guide

```bash
cd evolve-llm-100m
nvidia-smi
```
Kaggle **2× Tesla T4 (`sm_75`, 15.6 GB VRAM)** par verified winning settings:
- `torchrun --standalone --nproc_per_node=2` with **`--compile`**
- **`fp16` only** (Tesla T4 par native `bf16` tensor cores nahi hote!)
- `micro_bs=8`, `grad_accum=8`, `seq_len=1024` (effective global batch `131,072 tok/step`, VRAM `6.6 GB`)
- `lr=6e-4 -> 6e-5`, `warmup_steps=400`, `weight_decay=0.1`, `save_interval=250` (ya `500`)

Monthly LoRA retraining example:
```bash
python -m retraining.lora_trainer \
  --checkpoint data/checkpoints/evolve_100m_best.pt \
  --dataset data/retrain/monthly_dataset.jsonl \
  --epochs 2 --rank 16 --batch-size 4 --seq-len 512 --lr 1e-4 --merge \
  --adapter-out data/checkpoints/lora_adapter.pt \
  --merged-out data/checkpoints/evolve_100m_retrained.pt
```

---

## Optional Upgrades (Not Required)
- `pip install beautifulsoup4` — `WebScraper` automatically `bs4` use karega (warna built-in `html.parser`).
- `pip install chromadb` / `faiss-cpu` — `memory_engine.vector_store.optional_backends_status()` automatically detect karega.
- Custom embedding model pass karne ke liye: `LocalVectorStore(dim=384, embed_fn=your_fn)`.
