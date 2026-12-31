# Evolve-LLM (~100M Self-Evolving Bilingual AI)

Evolve-LLM ek **from-scratch, zero-extra-dependency** continual learning AI project hai jo Hindi (Devanagari), Hinglish, aur English mein baat kar sakta hai. Yeh sirf ek static Transformer nahi hai — iske saath persistent **multilingual vector memory**, **dynamic personality engine**, **autonomous Wikipedia skill learner**, **AST-safe Python tool sandbox**, aur **pure-PyTorch LoRA monthly retraining pipeline** built-in hai.

> **Zero External Bloat:** `chromadb`, `faiss`, `bs4`, `peft`, ya `playwright` ki zaroorat nahi hai. Core system `torch`, `numpy`, `requests`, aur Python stdlib (`sqlite3`, `html.parser`, `ast`) par seedha Windows/Linux/Colab mein chalta hai.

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
| Total Parameters | **~100.69M** (tied embeddings) |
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
evolve llm/
├── config.py                    # Central dataclasses (ModelConfig, TrainConfig, PathsConfig, etc.)
├── requirements.txt
├── main.py                      # Interactive CLI chat with /learn, /search, /prune, /run, /retrain-data
├── core_engine/
│   ├── model.py                 # CustomLLM (GQA+RoPE+SwiGLU) + pure-PyTorch LoRA helpers
│   ├── tokenizer.py             # CustomBPETokenizer (EN + HI + Hinglish special tokens)
│   ├── inference.py             # TextGenerator (KV-cache, top-k/top-p, streaming)
│   └── guardrail.py             # SelfReflectionGuardrail (EN/HI safety & repetition check)
├── memory_engine/
│   ├── vector_store.py          # Zero-dep SQLite + NumPy multilingual cosine vector store
│   ├── personality.py           # Persistent traits, ethics, user profile, prompt builder
│   └── memory_pruning.py        # Garbage, stale low-reward, and near-duplicate pruning
├── skill_engine/
│   ├── web_scraper.py           # requests + stdlib html.parser Wikipedia/web scraper
│   ├── tool_executor.py         # AST-validated safe Python sandbox with step/time limits
│   └── auto_updater.py          # Scheduled/one-shot autonomous learning + pruning job
├── retraining/
│   ├── dataset_builder.py       # High-reward memory + 30% raw-text replay JSONL builder
│   └── lora_trainer.py          # Pure-PyTorch monthly LoRA trainer & optional weight merge
└── scripts/                     # Data collection, tokenizer training, and pretraining scripts
```

---

## Quickstart Commands

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Collect Data & Train Tokenizer
```bash
python scripts/collect_data.py
python scripts/train_tokenizer.py
```

### 3. Train 100M Pilot Run (CPU/GPU smoke test)
```bash
python scripts/train_model.py --preset evolve_100m --max-steps 200
```
*(Fast check ke liye `--preset tiny_10m` bhi use kar sakte hain.)*

### 4. Run Interactive Chat
```bash
python main.py --verbose
```
Chat ke andar useful slash commands:
- `/learn Quantum computing` — English + Hindi Wikipedia scrape karke vector DB mein store karta hai
- `/search quantum` — stored memories mein cosine similarity search
- `/run math.sqrt(144) + 5` — safe Python sandbox mein calculation
- `/prune` — garbage, stale aur duplicate memories clean karta hai
- `/persona` — evolving personality sliders (`empathy`, `curiosity`, `technical_depth`, `humor`, `conciseness`, `hinglish_affinity`)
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
Outputs:
- Adapter: `checkpoints/lora_adapter.pt`
- Merged checkpoint (when `--merge` is passed): `checkpoints/evolve_100m_retrained.pt`

---

## Colab / Kaggle T4 GPU Full Pretraining Guide

100.69M model ko CPU par test/pilot ke liye chalaya ja sakta hai, lekin **real coherent Hindi + English language learning** ke liye T4 (16 GB VRAM) GPU strongly recommended hai:

1. **Upload project & mount Google Drive** (Colab):
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   %cd /content/drive/MyDrive/evolve-llm
   !pip install -q torch numpy scipy requests regex tqdm pydantic PyYAML safetensors
   ```
2. **Verify GPU:**
   ```bash
   nvidia-smi
   ```
3. **Collect larger bilingual corpus & train tokenizer** (aim for 100MB–1GB raw text in `data/raw_text/`).
4. **Full Pretraining on T4 (16 GB):**
   - Mixed precision (`use_amp=True`, fp16/bf16) aur gradient accumulation use karein:
     - `batch_size=8` (ya `16`), `grad_accum_steps=8`, `seq_len=512`–`1024`
     - `learning_rate=3e-4`, cosine decay to `3e-5`, `warmup_steps=500`
     - Har `save_interval=500` steps par checkpoint Google Drive mein save karein taaki disconnect hone par resume ho sake.
5. **Monthly Continual Retraining on Colab T4:**
   ```bash
   python -m retraining.lora_trainer \
     --checkpoint data/checkpoints/evolve_100m_latest.pt \
     --dataset data/retrain/monthly_dataset.jsonl \
     --epochs 2 --rank 16 --batch-size 4 --seq-len 512 --lr 1e-4 --merge
   ```
6. **Download merged checkpoint & run locally:**
   `checkpoints/evolve_100m_retrained.pt` ko local `data/checkpoints/` mein copy karein aur `python main.py` chalayein!

---

## Optional Upgrades (Not Required)
Agar baad mein install karna chahein:
- `pip install beautifulsoup4` — `WebScraper` automatically `bs4` use karega (warna built-in `html.parser`).
- `pip install chromadb` / `faiss-cpu` — `memory_engine.vector_store.optional_backends_status()` automatically detect karega.
- Custom embedding model pass karne ke liye: `LocalVectorStore(dim=384, embed_fn=your_fn)`.
