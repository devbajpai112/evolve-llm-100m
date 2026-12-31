# Publish Evolve-LLM v1 (100M) to GitHub & Hugging Face

## 1. Hugging Face (Model Weights — `~808 MB`)
1. Go to https://huggingface.co/settings/tokens → create a **Write** token (`hf_...`).
2. Run in PowerShell:
   ```powershell
   $env:HF_TOKEN = "hf_YOUR_TOKEN"
   python release_v1_100m/publish_to_hf.py --repo-id YOUR_HF_USERNAME/evolve-llm-100m-v1
   ```
   *(Uploads `evolve_100m_sft5_best.pt`, `evolve_100m_base_2b.pt`, `tokenizer/`, `hard_benchmark_report.json`, and `README.md` with honest `CC-BY-NC-SA-4.0` research license!)*

## 2. GitHub (Source Code Only — NO `.pt` files / NO `.db` / NO tokens!)
Git is not installed on this PC yet. Install it first:
```powershell
winget install Git.Git
winget install GitHub.cli
```
Then restart PowerShell and run:
```powershell
git init
git add .
git status   # verify ZERO .pt, .db, .npy, or token files appear!
git commit -m "Release Evolve-LLM v1 (100M) source code"
gh auth login
gh repo create evolve-llm-100m --public --source=. --remote=origin --push
```
*(The root `.gitignore` automatically blocks all checkpoints, databases, tokens, and internal datasets!)*
