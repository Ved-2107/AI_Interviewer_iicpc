# Measured Latency & Verification Report

All numbers below were measured directly on the final codebase in this session (no synthetic or estimated figures).

## 1. Test Suite (`pytest tests -v`)

- **Command**: `python -m pytest tests -v` (`STARTER_KIT_DIR=D:\Downloads\iicpc`)
- **Result**: `32 passed in 180.69s` (0 failed, 0 skipped)
- **Coverage**:
  - `tests/unit/test_b1_test_count.py` (5 tests): test count extraction across run output and build logs, tolerance checks, contradiction grounding
  - `tests/unit/test_b2_ai_only_evidence.py` (5 tests): AI-only injection quote verification, commit/code substring grounding
  - `tests/unit/test_b3_grader.py` (4 tests): wrong specifics contradiction, long vs short answer fairness, empty answer handling
  - `tests/unit/test_core_pipeline.py` (10 tests): JD requirement parsing, atomic claim extraction, `candidate_02` multi-author overclaim, `candidate_04` missing tech & injection, `candidate_05` third-party copyright/author attribution, `candidate_06` build failure, negation handling, custom interviewer question grading, Author vs Not Author verdicts, ranking determinism & uncertainty
  - `tests/personas/test_personas.py` (3 tests): P1/P2/P3 fairness (`Author`), P5/P9/P11 fluff/off-topic (`Inconclusive`), P14 custom questions
  - `tests/determinism/test_repro_and_edge_cases.py` (5 tests): 0 turns, 10-turn limit, delimiter/Unicode injection, 1 MB answer safety, non-native typos & brief answers

## 2. Harness End-to-End Runs (WSL Ubuntu, Python 3.14.4)

Harness limits: `start <= 600.0s`, all other methods (`suggest`, `asked`, `record`, `notes`, `report`) `<= 20.0s`, `rank <= 600.0s`.
Every run below passed with **`valid: true`**, **`exit_code: 0`**, **`problems: []`**, **`warnings: []`**, and **`violations: []`**.

| Run | Mode / Interface | `start` (s) | `suggest` mean (s) | `asked` mean (s) | `record` mean (s) | `notes` mean (s) | `report` (s) | Verdict |
|---|---|---|---|---|---|---|---|---|
| `candidate_01_copilot` | `copilot` (3 turns) | 1.721 | 0.103 | 0.0002 | 0.111 | 0.096 | 0.093 | `Inconclusive` |
| `candidate_01_ai_only` | `ai_only` (3+1 EOF) | 1.622 | 0.093 | 0.0002 | 0.099 | — | 0.102 | `Inconclusive` |
| `candidate_02_copilot` | `copilot` (3 turns) | 1.460 | 0.100 | 0.0002 | 0.096 | 0.088 | 0.097 | `Inconclusive` |
| `candidate_02_ai_only` | `ai_only` (1 turn) | 2.052 | 0.136 | 0.0002 | 0.131 | — | 0.097 | `Inconclusive` |
| `candidate_02_repro` | `repro` (run1 & run2 match) | 1.939 | 0.110 | 0.0002 | 0.113 | 0.113 | 0.104 | `Inconclusive` |
| `candidate_03_copilot` | `copilot` (3 turns) | 1.711 | 0.084 | 0.0002 | 0.090 | 0.084 | 0.094 | `Inconclusive` |
| `candidate_03_ai_only` | `ai_only` (1 turn) | 1.941 | 0.101 | 0.0002 | 0.115 | — | 0.106 | `Inconclusive` |
| `candidate_04_copilot` | `copilot` (3 turns) | 1.224 | 0.101 | 0.0002 | 0.097 | 0.095 | 0.099 | `Inconclusive` |
| `candidate_04_ai_only` | `ai_only` (1 turn) | 0.873 | 0.069 | 0.0001 | 0.064 | — | 0.067 | `Inconclusive` |
| `candidate_04_stdio` | `--cmd stdio_main.py` (`copilot`) | 2.435 | 0.155 | 0.0008 | 0.206 | 0.142 | 0.141 | `Inconclusive` |
| `candidate_05_copilot` | `copilot` (3 turns) | 0.869 | 0.060 | 0.0001 | 0.063 | 0.062 | 0.066 | `Inconclusive` |
| `candidate_05_ai_only` | `ai_only` (1 turn) | 1.367 | 0.093 | 0.0001 | 0.088 | — | 0.088 | `Inconclusive` |
| `candidate_06_copilot` | `copilot` (3 turns) | 1.245 | 0.087 | 0.0001 | 0.085 | 0.079 | 0.080 | `Inconclusive` |
| `candidate_06_ai_only` | `ai_only` (1 turn) | 1.433 | 0.077 | 0.0001 | 0.105 | — | 0.101 | `Inconclusive` |
| `rank_all` | `harness rank` (6 candidates, shared JD) | — | — | — | — | — | — | `0.452s` (`rank` call, 0 problems) |

### Windows `--cmd` Stdio Check with Model Present (`win_stdio_c04`)

- **Command**: `python -m harness run --cmd "python.exe -u adapters/stdio_main.py" --candidate candidates/candidate_04 --mode ai_only --script examples/scripts/demo_script.json` (`INTERVIEWER_MODEL_PATH` set to `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`)
- **Result**: `valid: True`, `exit_code: 0`, `problems: []`, `warnings: []`, `violations: []`
- **Timings**: `start: 4.625s`, `suggest mean: 0.078s`, `asked mean: 0.000s`, `record mean: 0.073s`, `notes mean: 0.078s`, `report: 0.078s`.

## 3. Local & Colab T4 LLM Benchmark (`scripts/bench_models.py`)

Evaluated `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` (`qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`, `1,117,320,768` bytes, Apache-2.0):

- **Colab NVIDIA Tesla T4 (`15,360 MiB`, `llama-cpp-python 0.4.12+cu130`, `n_gpu_layers=-1`, compact grammar `ws ::= [ ]?`)**:
  - `load: 1.26s`, `grammar_validity: 100.0%`, `label_accuracy: 77.3%`, `p50: 4.436s`, `p95: 6.645s`, `peak_vram: 2823 MB`, `peak_rss: 645 MB`.
  - Colab Cell 3 (`get_llm_runtime()`): `1.04s` load, `0.66s` probe, `llama_supports_gpu_offload: True`, `LLM ready: True`.
  - Colab Cell 4 (`run(InterviewerSystem())` on `candidate_01` `copilot` with live T4 LLM): `exit code 0`, `0 problem(s)`, `0 warning(s)` (59s total).
- **Local CPU (`llama-cpp-python 0.2.61`, `n_threads=4`, original grammar `ws ::= [ \t\n\r]*`)**: `load: 1.65s`, `grammar_validity: 100.0%`, `label_accuracy: 77.3%`, `p50: 33.080s`, `p95: 42.134s`, `peak_rss: 1295 MB`.
- **Local CPU (`llama-cpp-python 0.2.61`, `n_threads=4`, compact grammar `ws ::= [ ]?`)**: `load: 1.63s`, `grammar_validity: 100.0%`, `label_accuracy: 77.3%`, `p50: 24.362s`, `p95: 26.247s`, `peak_rss: 1267 MB`.
