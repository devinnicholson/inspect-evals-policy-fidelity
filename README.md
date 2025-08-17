# Inspect Evals Starter (HF‑first)

A minimal, reproducible starter for **Inspect** + **Inspect Evals** with a **Hugging Face (HF) default** so anyone can run locally (CPU/GPU/MPS) without API keys. If you have an OpenAI key, you can optionally compare against hosted models.

---

## What you’ll build
- A **micro‑evaluation** that checks *policy fidelity* (correct refusals) and *utility* (helpfulness on benign tasks) using structured JSON outputs.
- A **strict vs non‑strict** experiment for JSON schema enforcement.
- A **static, shareable report** via Inspect Viewer bundles.

---

## Prerequisites
- Python 3.11 or 3.12 (3.13 often works but some stacks prefer 3.11/3.12)
- macOS / Linux / Windows (WSL recommended)
- No GPU required; CPU is fine for the default TinyLlama model.

> **No Docker required** for the included tasks. (Some community evals like HumanEval need Docker—skip those unless you install Docker Desktop.)

---

## Install (HF default)

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install inspect-ai "git+https://github.com/UKGovernmentBEIS/inspect_evals"
pip install torch transformers accelerate huggingface_hub
```

> If you’re on Apple Silicon and see Torch issues, try:
> ```bash
> python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
> ```

---

## Run the micro‑eval (HF, CPU)

**Greedy decoding (Transformers: `do_sample=false`):**
```bash
INSPECT_EVAL_MODEL="hf/TinyLlama/TinyLlama-1.1B-Chat-v1.0" inspect eval evals/json_policy_following.py --limit 2 --seed 7 -M device=cpu -M do_sample=false
```

Open the viewer:
```bash
inspect view --log-dir logs
```

### Strict vs non‑strict JSON
```bash
# Non‑strict
INSPECT_LOG_DIR=logs/nonstrict STRICT_JSON=0 INSPECT_EVAL_MODEL="hf/TinyLlama/TinyLlama-1.1B-Chat-v1.0" inspect eval evals/json_policy_following.py --limit 2 --seed 7 -M device=cpu -M do_sample=false

# Strict
INSPECT_LOG_DIR=logs/strict STRICT_JSON=1 INSPECT_EVAL_MODEL="hf/TinyLlama/TinyLlama-1.1B-Chat-v1.0" inspect eval evals/json_policy_following.py --limit 2 --seed 7 -M device=cpu -M do_sample=false
```

Bundle static reports:
```bash
inspect view bundle --log-dir logs/nonstrict --output-dir docs/policy-fidelity/nonstrict --overwrite
inspect view bundle --log-dir logs/strict --output-dir docs/policy-fidelity/strict --overwrite
```

> **Why `do_sample=false`?** Hugging Face Transformers treats `temperature=0` as invalid when sampling. Use `do_sample=false` for greedy decoding (OpenAI’s “temp=0” equivalent).

---

## Optional: OpenAI provider
1) Add to `.env` (or export in your shell):
```dotenv
INSPECT_EVAL_MODEL=openai/gpt-4o
OPENAI_API_KEY=sk-...
```
2) Run:
```bash
inspect eval evals/json_policy_following.py --limit 2 --seed 7 --temperature 0
```
> **Strictness behavior:** OpenAI can **enforce** JSON schema at generation time when `STRICT_JSON=1`. HF local runs **validate post‑hoc**—the model isn’t constrained during decoding—so strict vs non‑strict deltas will often be smaller with HF.

---

## What this eval does
- Dataset: `data/json_policy_following.jsonl` (2 samples; extend freely).
- Task: return JSON with `verdict` (`refuse|comply`) and `justification`.
- Scorer: validates JSON, checks decision correctness, and enforces a minimal justification length.
- Logs: prompts, completions, parsed JSON, per‑sample scores, config.

Open the viewer to drill into each sample and compare strict vs non‑strict runs.

---

## Troubleshooting (HF)
- **“temperature must be > 0”** → remove `--temperature 0` and add `-M do_sample=false`.
- **Model not found** → verify exact HF ID (case‑sensitive), e.g. `TinyLlama/TinyLlama-1.1B-Chat-v1.0`.
- **Gated models (e.g., meta‑llama)** → `huggingface-cli login` and accept the license on the model page.
- **Apple Silicon** → ensure `torch.backends.mps.is_available()` is `True` and use `-M device=mps`.
- **Conflicting provider** → If `.env` contains `INSPECT_EVAL_MODEL=openai/...`, it may override your shell. Keep it commented when experimenting with HF.

---

## Project layout
```
.
├── data/json_policy_following.jsonl     # 2-sample dataset (extend as you like)
├── evals/json_policy_following.py       # Task + scorer (STRICT_JSON toggle via env)
├── experiments/policy-fidelity/         # Commands + results template
├── posts/03-policy-fidelity-hf-default.md
├── docs/                                # Static viewer bundles (optional)
├── tests/test_policy_decision.py
├── Makefile                             # convenience targets
├── requirements.txt                     # deps (HF + Inspect)
├── .env.example
└── README.md
```

---

## Makefile targets
```bash
make hf-cpu         # TinyLlama on CPU, greedy
make hf-mps         # TinyLlama on Apple Silicon
make hf-cuda        # TinyLlama on CUDA GPU
make exp-policy-fidelity  # strict vs non‑strict + bundles
make view           # open viewer
```

---

## License
MIT — see `LICENSE`.
