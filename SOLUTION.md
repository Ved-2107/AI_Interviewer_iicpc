# Solution

This submission implements the 7-method `InterviewerSystem` (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`) for both class/notebook mode (`adapters/notebook.py`) and JSON stdio mode (`adapters/stdio_main.py`), running completely offline at runtime.

## How it works

1. Resume and JD parsing (`interviewer/jd.py`, `interviewer/resume.py`, `interviewer/trust/`): Extracts job requirements and atomic resume claims, strips PII, and blocks prompt-injection strings in resumes, repos, and candidate answers so injected text is never followed or credited.
2. Repo and build checks (`interviewer/repo/`, `interviewer/verify.py`): Scans `git log --numstat`, authorship/blame, symbols, `build.log`, and `run_output.txt` to check whether claimed tech was actually built by the candidate and whether the repo compiles and passes tests.
3. Question plan (`interviewer/plan.py`, `interviewer/questions.py`): Builds up to a 10-question plan tied to specific files, symbols, commits, and gaps found in the repos.
4. Grading (`interviewer/judge.py`, `interviewer/llm/`): Runs deterministic anchor, contradiction, and quote checks first (`<0.21s` per turn). When GPU offload is available, it runs `Qwen2.5-Coder-1.5B-Instruct-Q4_K_M` with `judge_grammar.gbnf` (`temperature=0.0`, `seed=42`) and C stdout redirected to stderr. On CPU-only runs, it falls back cleanly to the deterministic grader to stay under the 20s turn limit.
5. Output and ranking (`interviewer/notes.py`, `interviewer/verdict.py`, `interviewer/rank.py`): Produces live notes, a final report (`Author`, `Inconclusive`, or `Not Author`) with verbatim quotes and repo evidence, and deterministic rankings across candidates.

## Verification

- `pytest tests -v`: 32 passed, 0 failed, 0 skipped.
- Harness runs: All 6 sample candidates (`candidate_01` to `candidate_06`) passed `copilot`, `ai_only`, `repro`, `--cmd` stdio, and `rank` with 0 problems, 0 warnings, and 0 timeouts.
- Colab Tesla T4 (`submission.ipynb`): Live LLM run on `candidate_01` (`copilot`) finished with exit code 0, 0 problems, and 0 warnings (`1.26s` load, `100.0%` grammar validity, `4.436s` p50, `6.645s` p95, `2823 MB` VRAM).
