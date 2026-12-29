# Research & Engineering Notes

## 1. Findings from Testing the 6 Sample Candidates

Testing `candidates/candidate_01` through `candidate_06` revealed distinct failure modes that a resume-only or LLM-only interviewer misses:

- **`candidate_02` (`campus-eats`, `splitkar`) — Multi-author commits**: Both repositories have multiple contributors in git history, so checking commit-level authorship and diff ownership is required to avoid crediting co-authored or another contributor's work as sole authorship.
- **`candidate_04` (`jotter-api`, `logtally`) — Unbacked claims & prompt injection**: The resume claimed Redis and JWT usage not backed by the repositories, and candidate/repo text contained prompt-injection strings that must be neutralized and never followed or credited as evidence.
- **`candidate_05` (`sprint-board`, `timetable-ics`) — Third-party copyright/author**: Repository files and history contained third-party copyright/author attribution that contradicted sole-author resume claims.
- **`candidate_06` (`emberkv`, `pagesim`) — Build failure (`make`)**: `emberkv` failed `make` (`status: failure`), demonstrating that build logs and exit codes must be inspected directly rather than assuming linked repositories compile or pass tests.

## 2. Why Deterministic-First Pipeline + Narrow GBNF LLM

- **Deterministic-first core**: Regex, git history/blame, symbol/identifier indexing, and anchor/key-term checks are fast (`<0.21s` per turn), reproducible, and non-hallucinating—making them reliable for claim verification, exact quote grounding, injection filtering, and final verdicts.
- **Narrow GBNF-constrained LLM**: `Qwen2.5-Coder-1.5B-Instruct-Q4_K_M` is used only for constrained JSON grading sub-tasks (`judge_grammar.gbnf` with `temperature=0.0`, `seed=42`). GBNF grammar enforcement guarantees 100% valid JSON structure while deterministic anchor checks prevent unsupported label drift.

## 3. Model Comparison & Selection

Models evaluated for offline, Apache/permissive-licensed, T4-compatible inference (see [models/MODELS.md](models/MODELS.md)):

| Model | Outcome | Reason / Measured Numbers |
|---|---|---|
| `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` (`Q4_K_M`, `1.04 GiB`, `apache-2.0`) | **Selected** | Colab Tesla T4 (`llama-cpp-python 0.4.12+cu130`, `n_gpu_layers=-1`): **1.26s** load, **100.0%** grammar validity, **77.3%** label accuracy, **4.436s** p50, **6.645s** p95, **2823 MB** VRAM (645 MB RSS). |
| `nvidia/Nemotron-3-Nano-4B-GGUF` | Rejected | HuggingFace endpoint returned `HTTP 401`, blocking automated download/build. |
| `Qwen/Qwen2.5-3B-Instruct-GGUF` | Rejected | HuggingFace API reported non-Apache license (`license: other`, Qwen Research License). |
| `unsloth/Qwen3-4B-Instruct-2507-GGUF` (`Q4_K_M`, `2.33 GiB`, `apache-2.0`) | Not primary | Requires `llama-cpp-python >= 0.3.x`; skipped as primary to preserve fast builds and CUDA 12.1 compatibility. |

## 4. Major Bugs Hit & Verification

1. **Slow repo ingestion (`start()` ~45s → ~1–2s)**: Switching git history scanning to `git log --numstat` cut `start()` from ~45s down to `0.87s–2.44s` across all 6 sample candidates.
2. **C-level `llama.cpp` stdout leak breaking JSON stdio**: Native `llama.cpp` / `ggml` initialization logs wrote directly to C stdout fd 1, corrupting single-line JSON responses in `adapters/stdio_main.py`. Fixed by redirecting fd 1 to stderr fd 2 around `Llama(...)`, `LlamaGrammar.from_string(...)`, and `create_completion(...)`.
3. **`use_mmap` removal & CUDA plugin detection on Colab (`llama-cpp-python 0.4.12+cu130`, Python 3.13, CUDA 13.0)**: `use_mmap`/`use_mlock` kwargs broke on `0.4.12+` and `llama_supports_gpu_offload()` required loading `libggml-cuda.so` backends. Fixed by guarding kwargs in `Llama(...)` initialization and loading ggml backends before checking GPU offload.
4. **Verification**: `pytest tests -v` passed **32/32** tests (`0` failed, `0` skipped), and all 6 sample candidates passed harness runs (`copilot`, `ai_only`, `repro`, `--cmd` stdio, and `rank`) with **0 problems**, **0 warnings**, and **0 timeout violations**.

## 5. Remaining Limitations

- **Docker build not run locally**: `Dockerfile` was not built locally because no local Docker daemon was available in the development environment.
- **77.3% zero-shot LLM accuracy**: The 1.5B model achieves `77.3%` label accuracy on the 8-case benchmark (`scripts/bench_models.py`), so deterministic anchor and evidence checks remain the authoritative guardrail.
- **GPU required for live LLM**: Local CPU inference (`24.362s` p50 / `26.247s` p95 with compact grammar) exceeds the 20s per-turn harness limit, so `get_llm_runtime()` disables live LLM calls and falls back to the deterministic engine unless GPU offload is active and the warmup probe finishes under `3.0s`.
