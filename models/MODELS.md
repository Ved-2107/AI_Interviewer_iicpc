# Models

## Primary Selected Model: Qwen2.5-Coder-1.5B-Instruct Q4_K_M

- **Model ID**: `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF`
- **File**: `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`
- **Architecture**: `qwen2` (supported by `llama-cpp-python >= 0.2.61`)
- **Quantization**: `Q4_K_M` (4-bit medium)
- **Exact Size**: `1,117,320,768` bytes (~1.04 GiB)
- **License**: `apache-2.0`
- **Source**: https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
- **SHA-256**: `cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046` (verified on disk)

## Selection & Measured Benchmarks

Evaluated with `scripts/bench_models.py` (8 technical answer grading cases, GBNF `judge_grammar.gbnf`):

| Variant / Configuration | Hardware | Load (s) | Grammar Valid | Label Acc | p50 (s) | p95 (s) | Peak VRAM (MB) | Peak RSS (MB) |
|---|---|---|---|---|---|---|---|---|
| `Qwen2.5-Coder-1.5B-Q4_K_M` (`ws ::= [ ]?`) | **Colab Tesla T4 (15,360 MiB, `0.4.12+cu130`, `n_gpu_layers=-1`)** | **1.26** | **100.0%** | **77.3%** | **4.436** | **6.645** | **2823** | **645** |
| `Qwen2.5-Coder-1.5B-Q4_K_M` (`ws ::= [ ]?`) | Local CPU (`n_threads=4`, `n_gpu_layers=0`) | 1.63 | 100.0% | 77.3% | 24.362 | 26.247 | — | 1267 |
| `Qwen2.5-Coder-1.5B-Q4_K_M` (`ws ::= [ \t\n\r]*`) | Local CPU (`n_threads=4`, `n_gpu_layers=0`) | 1.65 | 100.0% | 77.3% | 33.080 | 42.134 | — | 1295 |

Notes on compared candidates:
1. **`Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` (`Q4_K_M`)** — **Selected**: `apache-2.0` license, verified SHA-256, 1.04 GiB footprint (fits easily within 16 GB T4 VRAM and 12 GB Colab RAM), 100.0% GBNF grammar compliance, 77.3% zero-shot label accuracy paired with deterministic verifier guardrails.
2. **`Qwen/Qwen2.5-3B-Instruct-GGUF`** — **Rejected**: HuggingFace API reports non-Apache license (`license: other`, Qwen Research License).
3. **`nvidia/Nemotron-3-Nano-4B-GGUF`** — **Rejected**: HuggingFace endpoint returned `HTTP 401` (not publicly accessible for automated build/download).
4. **`unsloth/Qwen3-4B-Instruct-2507-GGUF` (`Q4_K_M`)** — Secondary candidate (`apache-2.0`, 2.33 GiB, requires `llama-cpp-python >= 0.3.x`); not selected as primary to preserve fast builds and CUDA 12.1 compatibility on `llama-cpp-python==0.2.67`.

## Build-Time & Setup Verification

- `Dockerfile`: downloads `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` into `/opt/models/model.gguf` and verifies `sha256sum` during build (build fails on mismatch; runtime executes with `--network none`).
- `submission.ipynb`: downloads and SHA-256 verifies the same model in the setup cell prior to offline evaluation cells.

## Runtime Configuration & Timeout Guard

- **`llama-cpp-python`**: `0.2.67` (CUDA 12.1 / Turing `sm_75` for T4)
- **`n_gpu_layers`**: `-1` (all layers offloaded to GPU when CUDA is available)
- **`n_ctx`**: `2048`
- **`n_threads`**: `min(8, max(2, os.cpu_count() or 4))`
- **`n_batch`**: `512`
- **`temperature` / `top_k` / `seed`**: `0.0` / `1` / `42` (greedy, deterministic)
- **Stdout Isolation**: C/C++ stdout fd 1 is redirected to stderr fd 2 around `Llama(...)`, `LlamaGrammar.from_string(...)`, and `create_completion(...)` so stdio JSON lines on stdout are never corrupted.
- **20s Budget Guard**: `get_llm_runtime()` checks `llama_supports_gpu_offload()` and measures `_self_test()` latency; if GPU offload is unavailable or the probe exceeds `3.0s` (unless `INTERVIEWER_ALLOW_SLOW_LLM=1`), live generation is disabled cleanly so every turn stays strictly under the 20s harness limit via the deterministic engine.
