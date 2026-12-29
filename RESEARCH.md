# Research Notes

## What we found on the 6 sample candidates

Running the system against `candidate_01` to `candidate_06` showed a few clear issues that resume-only checks miss:
- `candidate_02` (`campus-eats`, `splitkar`): Both repos have multiple authors in git history, so we had to check commit authorship and diff ownership instead of assuming the candidate wrote everything.
- `candidate_04` (`jotter-api`, `logtally`): The resume claimed Redis and JWT even though neither was actually implemented in the repos. The text also had prompt-injection strings that needed to be ignored and not credited as evidence.
- `candidate_05` (`sprint-board`, `timetable-ics`): The repos contained third-party copyright headers and outside author attribution that conflicted with sole-author claims.
- `candidate_06` (`emberkv`, `pagesim`): `emberkv` failed `make`, which showed why we had to check build logs and exit codes directly instead of assuming a linked repo builds cleanly.

## Why deterministic-first + narrow GBNF LLM

Regex, git history/blame, symbol search, and anchor checks are fast (under 0.21s per turn) and do not hallucinate, so they handle claim verification, quote grounding, injection filtering, and final verdicts. The 1.5B LLM is only used for narrow JSON grading sub-tasks constrained by `judge_grammar.gbnf`, so it always returns valid JSON while deterministic anchor checks keep the labels grounded.

## Models compared and why Qwen2.5-Coder-1.5B-Instruct-Q4_K_M

- `nvidia/Nemotron-3-Nano-4B-GGUF`: Skipped because HuggingFace returned HTTP 401 during download.
- `Qwen/Qwen2.5-3B-Instruct-GGUF`: Skipped because HuggingFace listed a non-Apache license (`license: other`, Qwen Research License).
- `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` (`Q4_K_M`, 1.04 GiB, Apache-2.0): Selected. Measured on Colab Tesla T4 (`llama-cpp-python 0.4.12+cu130`, `n_gpu_layers=-1` in `models/MODELS.md`): 1.26s load, 100.0% grammar validity, 77.3% label accuracy, 4.436s p50, 6.645s p95, and 2823 MB VRAM (645 MB RSS).

## Bugs hit and how we verified the fixes

- Slow repo scanning: Switching to `git log --numstat` cut `start()` from ~45s down to ~1-2s (`0.87s` to `2.44s` across the 6 sample candidates).
- Stdio corruption: C-level logs from `llama.cpp` leaked to stdout and broke JSON-over-stdio in `adapters/stdio_main.py`. Redirecting C stdout fd 1 to stderr fd 2 around `Llama`, grammar loading, and completion fixed it.
- Colab `llama-cpp-python 0.4.12+cu130` (Python 3.13 / CUDA 13.0): `use_mmap` / `use_mlock` kwargs broke on `0.4.12+`, and GPU offload detection needed `libggml-cuda.so` loaded first. Guarding those kwargs and loading the ggml backend before checking offload resolved it.
- Verification: `pytest tests -v` passed all 32 tests (0 failed, 0 skipped), and all 6 sample candidates passed the harness (`copilot`, `ai_only`, `repro`, `--cmd` stdio, and `rank`) with 0 problems and 0 warnings.

## Remaining limitations

- `Dockerfile` was not built locally because there is no local Docker daemon on this machine.
- Zero-shot LLM label accuracy is 77.3% on our 8-case benchmark, so deterministic anchor checks still back up every grading decision.
- CPU inference (24.362s p50 with compact grammar) is slower than the 20s per-turn limit, so `get_llm_runtime()` disables live LLM calls and falls back to the deterministic engine unless GPU offload is active.
