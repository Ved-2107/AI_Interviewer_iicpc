# Evidence-Grounded AI Interviewer

Submission for **IICPC Winter AI Hackathon 2026 — Asysment AI Interviewing Track**.

This system verifies candidate resumes against their git repositories, generates a 10-question interview plan, grades candidate responses against repo-derived answer keys, and outputs grounded reports and rankings completely offline at runtime.

---

## Verified Highlights

- **Test Suite (`pytest tests -v`)**: `32 passed` in `119.19s` (unit, persona fairness, determinism, injection/adversarial, and ranking tests).
- **Harness Validation**: All 6 sample candidates (`candidate_01`–`candidate_06`) pass `copilot`, `ai_only`, `repro`, `--cmd` stdio, and `rank` modes with `0` problems, `0` warnings, and `0` timeout violations (`start`: `0.87s–2.44s`, per-turn methods: `<0.21s`, `rank`: `0.45s`).
- **Google Colab Tesla T4 GPU (`submission.ipynb`)**:
  - Model: `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` (`qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`, Apache-2.0, `1.04 GiB`).
  - `run(InterviewerSystem())` with live T4 LLM: `exit code 0`, `0 problem(s)`, `0 warning(s)`.
  - T4 GPU benchmark (`scripts/bench_models.py`, 8 cases): `1.26s` load, `100.0%` GBNF grammar validity, `77.3%` label accuracy, `4.436s` p50 latency, `6.645s` p95 latency, `2823 MB` VRAM, `645 MB` RSS.

Detailed numbers are in [docs/LATENCY_REPORT.md](docs/LATENCY_REPORT.md), [models/MODELS.md](models/MODELS.md), and [lab_notebook/KNOWN_FAILURES.md](lab_notebook/KNOWN_FAILURES.md).

---

## Quick Start

### 1. Google Colab / Kaggle (`submission.ipynb`)
1. Open [submission.ipynb](submission.ipynb) in Google Colab (**Runtime → Change runtime type → T4 GPU**) or Kaggle (**GPU T4 x2**).
2. Run the setup cells (clones repo if needed, installs CUDA `llama-cpp-python`, downloads and SHA-256 verifies the GGUF model, and runs the T4 warmup self-test).
3. Ensure the starter kit (`harness/`, `candidates/`, `ranking/`) is mounted or extracted in `/content/`, then run the final cell (`run(InterviewerSystem())`).

### 2. Local Harness (`--class` / `--cmd` / `rank`)
```bash
cd /path/to/starter-kit
PYTHONPATH=/path/to/ai-interviewer python3 -m harness run \
  --class /path/to/ai-interviewer/adapters/notebook.py:InterviewerSystem \
  --candidate candidates/candidate_01 \
  --mode copilot \
  --script examples/scripts/demo_script.json
```

Stdio protocol check:
```bash
PYTHONPATH=/path/to/ai-interviewer python3 -m harness run \
  --cmd "python3 -u /path/to/ai-interviewer/adapters/stdio_main.py" \
  --candidate candidates/candidate_04 \
  --mode ai_only \
  --script examples/scripts/demo_script.json
```

### 3. Docker
```bash
docker build -t submission .
cd /path/to/starter-kit
python3 -m harness run --docker-image submission --gpus all \
  --candidate candidates/candidate_01 --mode copilot
```

### 4. Tests
```bash
cd /path/to/ai-interviewer
STARTER_KIT_DIR=/path/to/starter-kit PYTHONPATH=. python3 -m pytest tests -v
```

---

## Repository Layout

```text
├── adapters/
│   ├── notebook.py         # Notebook/class entrypoint (InterviewerSystem)
│   └── stdio_main.py       # Single-line JSON stdin/stdout entrypoint
├── interviewer/
│   ├── core.py             # 7-method InterviewerSystem + turn state machine
│   ├── jd.py, resume.py    # JD requirement & resume claim parsing + PII firewall
│   ├── repo/               # Git history/blame, symbol map, BM25/identifier index, build logs
│   ├── verify.py           # Resume-vs-repo claim verification & authorship checks
│   ├── plan.py, questions.py # 10-question plan & repo-grounded answer keys
│   ├── judge.py            # Hybrid deterministic + GBNF-constrained LLM grading
│   ├── trust/              # Prompt-injection detection & PII redaction
│   ├── notes.py, verdict.py, rank.py # Live notes, verdict policy, candidate ranking
│   └── llm/                # llama.cpp runtime, stdout fd isolation, GBNF grammars
├── tests/                  # Unit, persona, determinism, and adversarial tests
├── scripts/                # Model benchmark & full-sample harness runner
├── Dockerfile              # Multi-stage CUDA 12.1 container (T4 sm_75)
├── requirements.lock       # Pinned dependencies
└── submission.ipynb        # Colab/Kaggle T4 notebook entrypoint
```
