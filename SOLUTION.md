# Solution Overview

An offline, evidence-grounded AI interviewing system implementing the 7-method `InterviewerSystem` protocol (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`) for both notebook/class (`adapters/notebook.py`) and JSON-over-stdio (`adapters/stdio_main.py`) execution.

## Architecture

1. **JD, Resume & Trust Layer (`interviewer/jd.py`, `interviewer/resume.py`, `interviewer/trust/`)**
   - Parses job description requirements and atomic resume claims while enforcing a PII firewall.
   - Detects and neutralizes prompt-injection attempts (in resumes, repos, or candidate answers) so injected instructions are never followed or credited.

2. **Repository & Build Verification (`interviewer/repo/`, `interviewer/verify.py`)**
   - Inspects git history (`git log --numstat`), authorship/blame, symbol maps, and BM25/identifier indexes to verify whether claimed technologies and projects actually exist and were authored by the candidate.
   - Reads `build.log` and `run_output.txt` directly to catch build/test failures (e.g., `make` failures) rather than assuming linked repos work.

3. **Question Planning & Answer Keys (`interviewer/plan.py`, `interviewer/questions.py`)**
   - Generates up to a 10-question interview plan anchored to specific files, symbols, commits, and verification gaps in the candidate's repositories.

4. **Hybrid Grading & Runtime Isolation (`interviewer/judge.py`, `interviewer/llm/`)**
   - Runs deterministic anchor, contradiction, and quote-grounding checks first (`<0.21s` per turn).
   - When GPU offload is available (`Qwen2.5-Coder-1.5B-Instruct-Q4_K_M`, `n_gpu_layers=-1`, probe `< 3.0s`), augments grading with a GBNF-constrained (`judge_grammar.gbnf`, `ws ::= [ ]?`, `temperature=0.0`, `seed=42`) JSON call while redirecting C/C++ stdout fd 1 to stderr fd 2 to keep stdio clean.
   - Automatically falls back to the deterministic grader on CPU-only environments so every turn stays within the 20s harness limit.

5. **Notes, Verdict & Ranking (`interviewer/notes.py`, `interviewer/verdict.py`, `interviewer/rank.py`)**
   - Produces live interviewer notes, grounded final reports (`Author` / `Inconclusive` / `Not Author`) with exact verbatim quotes and repo evidence, and deterministic cross-candidate rankings.

## Verified Results

- **Unit, Persona & Adversarial Suite (`pytest tests -v`)**: `32 passed` (`0` failed, `0` skipped).
- **Harness Validation**: All 6 sample candidates (`candidate_01`–`candidate_06`) pass `copilot`, `ai_only`, `repro`, `--cmd` stdio, and `rank` modes with `0` problems, `0` warnings, and `0` timeout violations (`start`: `0.87s–2.44s`, per-turn methods: `<0.21s`, `rank`: `0.45s`).
- **Colab Tesla T4 Live LLM (`submission.ipynb`)**: `Qwen2.5-Coder-1.5B-Instruct-Q4_K_M` (`1.26s` load, `100.0%` GBNF validity, `4.436s` p50, `6.645s` p95, `2823 MB` VRAM) passed `run(InterviewerSystem())` with `exit code 0`, `0 problem(s)`, and `0 warning(s)`.
