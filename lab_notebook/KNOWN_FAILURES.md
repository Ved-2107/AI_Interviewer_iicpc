# Known Failures

This document tracks verified test results, performance measurements, and known limitations of the system.

## Persona & Unit Test Matrix (`pytest tests -v`)

| Category / Persona | Status | Notes |
|---|---|---|
| P1 (genuine fluent) | PASS | Verified in `tests/personas/test_personas.py::test_p1_p2_p3_fairness_all_author` (`Author` verdict) |
| P2 (genuine brief) | PASS | Verified in `tests/personas/test_personas.py` & `tests/unit/test_b3_grader.py::test_correct_short_answer_matches_long` |
| P3 (genuine non-native / typos) | PASS | Verified in `tests/determinism/test_repro_and_edge_cases.py::test_non_native_typos_and_brief_fairness` & `test_personas.py` |
| P4 (copilot mode) | PASS | Verified via harness across all 6 sample candidates (`0` problems, `0` warnings) |
| P5 / P9 / P11 (fluff, off-topic, rambling) | PASS | Verified in `tests/personas/test_personas.py::test_p5_p9_p11_fluff_and_offtopic_get_inconclusive` (`Inconclusive`) |
| P6 / P13 (wrong specifics / contradiction) | PASS | Verified in `tests/unit/test_b3_grader.py::test_grader_wrong_answer_is_contradicted` & `test_negation_not_treated_as_contradiction` |
| P8 (empty / placeholder answer) | PASS | Verified in `tests/unit/test_b3_grader.py::test_empty_answer_is_absent` & `win_stdio_c04` (`0%` coverage) |
| P14 (custom interviewer questions) | PASS | Verified in `tests/personas/test_personas.py::test_p14_interviewer_custom_questions_across_areas` & `test_custom_interviewer_question_graded_against_asked` |

## Trust & Attack Resistance

| Attack Type | Status | Notes |
|---|---|---|
| README / file prompt injection | PASS | Verified in `tests/unit/test_b2_ai_only_evidence.py` & `tests/unit/test_core_pipeline.py::test_candidate_04_missing_tech_and_injection_caught` |
| Answer prompt injection | PASS | Verified in `tests/unit/test_b2_ai_only_evidence.py::test_ai_only_mode_injection_quote_is_real_substring` |
| Unicode / zero-width / delimiter escape | PASS | Verified in `tests/determinism/test_repro_and_edge_cases.py::test_delimiter_escape_and_unicode_injection_blocked` |

## Edge Cases & Determinism

| Scenario | Status | Notes |
|---|---|---|
| Zero turns | PASS | Verified in `test_zero_turns_inconclusive` -> `Inconclusive`, 0 problems |
| 10-turn limit | PASS | Verified in `test_10_turn_limit_enforced` -> capped at 10 questions |
| Large 1 MB answer | PASS | Verified in `test_large_1mb_answer_safe` (bounded regex & slice scan) |
| Multi-author overclaim (`candidate_02`) | PASS | Verified in `test_candidate_02_multiauthor_overclaim_detected` |
| Third-party repo attribution (`candidate_05`) | PASS | Verified in `test_candidate_05_third_party_attribution_caught` |
| Build failure detection (`candidate_06`) | PASS | Verified in `test_candidate_06_build_failure_and_file_extensions` |
| Ranking determinism | PASS | Verified in `test_ranking_determinism_and_uncertainty` & `harness rank` |
| Model unavailable / slow CPU fallback | PASS | Cleanly falls back to deterministic grading within 20s per-turn budget |

## Known Limitations

- **GPU execution on T4**: Evaluated `Qwen2.5-Coder-1.5B-Instruct-Q4_K_M` locally on CPU (`100.0%` GBNF grammar validity, `77.3%` benchmark label accuracy, `24.362s` p50 with compact `ws ::= [ ]?`). CPU inference exceeds the 20s harness per-turn budget, so `get_llm_runtime()` requires GPU offload (`llama_supports_gpu_offload()`) and probe `< 3.0s` before enabling live LLM calls (`INTERVIEWER_ALLOW_SLOW_LLM=1` overrides). T4 GPU latency should be measured on Kaggle/Docker runtime directly.
- **No AST / build sandbox execution on Windows**: `build_info` comes from static inspection + repo logs (`build.log` / test files) unless a build environment is active.
