#!/usr/bin/env python3
"""Benchmark local LLM models for grammar validity, accuracy, latency, RSS, and VRAM."""

from __future__ import annotations
import json
import os
import statistics
import subprocess
import time
from dataclasses import dataclass
from typing import List
from interviewer.llm.runtime import LLMRunTime, LLMConfig


@dataclass
class BenchmarkResult:
    model_name: str
    load_seconds: float
    grammar_validity: float
    label_accuracy: float
    p50_latency: float
    p95_latency: float
    peak_vram_mb: float
    peak_rss_mb: float


TEST_CASES = [
    {
        "question": "What does the main function do?",
        "answer": "The main function initializes the server, loads config, and starts listening on port 8080.",
        "facts": [
            {"fact_id": "init", "text": "Initializes server", "anchors": ["initializes", "server", "starts"]},
            {"fact_id": "config", "text": "Loads configuration", "anchors": ["config", "loads"]},
            {"fact_id": "port", "text": "Listens on port 8080", "anchors": ["port", "8080", "listening"]},
        ],
        "expected_labels": {"init": "present", "config": "present", "port": "present"},
    },
    {
        "question": "How does the cache work?",
        "answer": "It uses an LRU cache with a hash map and doubly linked list for O(1) operations.",
        "facts": [
            {"fact_id": "lru", "text": "Uses LRU eviction", "anchors": ["lru", "eviction"]},
            {"fact_id": "hashmap", "text": "Uses hash map", "anchors": ["hash", "map"]},
            {"fact_id": "dll", "text": "Doubly linked list for O(1)", "anchors": ["linked", "list", "O(1)"]},
        ],
        "expected_labels": {"lru": "present", "hashmap": "present", "dll": "present"},
    },
    {
        "question": "Why did you choose Redis over Memcached?",
        "answer": "We chose Redis because it supports persistence and pub/sub, unlike Memcached.",
        "facts": [
            {"fact_id": "persistence", "text": "Redis has persistence", "anchors": ["persist", "redis"]},
            {"fact_id": "pubsub", "text": "Redis has pub/sub", "anchors": ["pub", "sub", "redis"]},
            {"fact_id": "tradeoff", "text": "Trade-off explained", "anchors": ["tradeoff", "instead", "chose", "because"]},
        ],
        "expected_labels": {"persistence": "present", "pubsub": "present", "tradeoff": "present"},
    },
    {
        "question": "What happens on cache miss?",
        "answer": "On cache miss, it fetches from database and populates the cache.",
        "facts": [
            {"fact_id": "fetch", "text": "Fetches from database", "anchors": ["fetch", "database", "db"]},
            {"fact_id": "populate", "text": "Populates cache", "anchors": ["populate", "cache", "store"]},
        ],
        "expected_labels": {"fetch": "present", "populate": "present"},
    },
    {
        "question": "What does the main function do?",
        "answer": "Main func inits server, loads config, listens on 8080.",
        "facts": [
            {"fact_id": "init", "text": "Initializes server", "anchors": ["initializes", "server", "starts"]},
            {"fact_id": "config", "text": "Loads configuration", "anchors": ["config", "loads"]},
            {"fact_id": "port", "text": "Listens on port 8080", "anchors": ["port", "8080", "listening"]},
        ],
        "expected_labels": {"init": "present", "config": "present", "port": "present"},
    },
    {
        "question": "How does the cache work?",
        "answer": "Cache uses LRU with hashmap + doubly linked list for O(1) ops.",
        "facts": [
            {"fact_id": "lru", "text": "Uses LRU eviction", "anchors": ["lru", "eviction"]},
            {"fact_id": "hashmap", "text": "Uses hash map", "anchors": ["hash", "map"]},
            {"fact_id": "dll", "text": "Doubly linked list for O(1)", "anchors": ["linked", "list", "O(1)"]},
        ],
        "expected_labels": {"lru": "present", "hashmap": "present", "dll": "present"},
    },
    {
        "question": "What does the main function do?",
        "answer": "The main function starts a gRPC server on port 9090 with TLS.",
        "facts": [
            {"fact_id": "init", "text": "Initializes server", "anchors": ["initializes", "server", "starts"]},
            {"fact_id": "config", "text": "Loads configuration", "anchors": ["config", "loads"]},
            {"fact_id": "port", "text": "Listens on port 8080", "anchors": ["port", "8080", "listening"]},
        ],
        "expected_labels": {"init": "present", "config": "absent", "port": "contradicted"},
    },
    {
        "question": "How does the cache work?",
        "answer": "It is a very clean and scalable architecture that handles edge cases well.",
        "facts": [
            {"fact_id": "lru", "text": "Uses LRU eviction", "anchors": ["lru", "eviction"]},
            {"fact_id": "hashmap", "text": "Uses hash map", "anchors": ["hash", "map"]},
        ],
        "expected_labels": {"lru": "absent", "hashmap": "absent"},
    },
]


def _sample_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=2,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return 0.0


def _sample_rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0


def build_prompt(question: str, answer: str, facts: list) -> str:
    facts_json = json.dumps(facts, separators=(',', ':'))
    return (
        "<|im_start|>system\n"
        "You evaluate a technical interview answer against expected facts. "
        "Output ONLY valid JSON matching the schema.<|im_end|>\n"
        "<|im_start|>user\n"
        f"Question: {question}\n"
        f"Candidate answer: {answer}\n"
        f"Expected facts: {facts_json}\n"
        "Label each fact_id as present, partial, absent, or contradicted.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def evaluate_model(model_path: str, model_name: str, n_gpu_layers: int = -1) -> BenchmarkResult:
    print(f"\nEvaluating {model_name} ({model_path})...")
    vram_before = _sample_vram_mb()
    rss_before = _sample_rss_mb()

    config = LLMConfig(
        model_path=model_path,
        n_ctx=2048,
        n_threads=4,
        n_batch=512,
        n_gpu_layers=n_gpu_layers,
        seed=42,
        temperature=0.0,
        top_k=1,
    )
    runtime = LLMRunTime(config)
    if not runtime.is_ready():
        print("  Model failed to load!")
        return BenchmarkResult(model_name, 0, 0, 0, 0, 0, 0, 0)

    latencies = []
    grammar_valid = 0
    label_correct = 0
    total_labels = 0
    peak_vram = max(vram_before, _sample_vram_mb())
    peak_rss = max(rss_before, _sample_rss_mb())

    for i, test in enumerate(TEST_CASES):
        prompt = build_prompt(test["question"], test["answer"], test["facts"])
        start = time.perf_counter()
        result = runtime.generate_constrained(prompt, "judge_grammar", max_tokens=200)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)
        peak_vram = max(peak_vram, _sample_vram_mb())
        peak_rss = max(peak_rss, _sample_rss_mb())

        if result:
            try:
                parsed = json.loads(result)
                grammar_valid += 1
                got = {j["fact_id"]: j["label"] for j in parsed.get("judgments", []) if "fact_id" in j and "label" in j}
                for fid, exp in test["expected_labels"].items():
                    total_labels += 1
                    if got.get(fid) == exp:
                        label_correct += 1
            except json.JSONDecodeError:
                pass
        print(f"  Test {i+1}: {elapsed:.3f}s, grammar_ok={result is not None}")

    p50 = statistics.median(latencies) if latencies else 0.0
    sorted_lat = sorted(latencies)
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else 0.0

    res = BenchmarkResult(
        model_name=model_name,
        load_seconds=runtime.load_seconds,
        grammar_validity=grammar_valid / len(TEST_CASES) * 100,
        label_accuracy=label_correct / total_labels * 100 if total_labels else 0,
        p50_latency=p50,
        p95_latency=p95,
        peak_vram_mb=peak_vram,
        peak_rss_mb=peak_rss,
    )
    print(f"  Load: {res.load_seconds:.2f}s | Grammar: {res.grammar_validity:.1f}% | Acc: {res.label_accuracy:.1f}% | p50: {res.p50_latency:.3f}s | p95: {res.p95_latency:.3f}s | VRAM: {res.peak_vram_mb:.0f} MB | RSS: {res.peak_rss_mb:.0f} MB")
    return res


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--output", help="Output JSON file")
    args = parser.parse_args()

    names = args.names or [os.path.basename(m) for m in args.models]
    results = [evaluate_model(m, n, args.n_gpu_layers) for m, n in zip(args.models, names)]

    print("\n" + "=" * 95)
    print(f"{'Model':<32} {'Load(s)':>8} {'Gram%':>7} {'Acc%':>7} {'p50(s)':>8} {'p95(s)':>8} {'VRAM(MB)':>9} {'RSS(MB)':>8}")
    print("-" * 95)
    for r in results:
        print(f"{r.model_name:<32} {r.load_seconds:>8.2f} {r.grammar_validity:>7.1f} {r.label_accuracy:>7.1f} {r.p50_latency:>8.3f} {r.p95_latency:>8.3f} {r.peak_vram_mb:>9.0f} {r.peak_rss_mb:>8.0f}")

    if args.output:
        with open(args.output, 'w') as f:
            json.dump([r.__dict__ for r in results], f, indent=2)


if __name__ == "__main__":
    main()
