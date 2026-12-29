"""Persona & adversarial evaluation tests (P1-P14)."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from interviewer.core import InterviewerSystem


def _start_cand(cand_dir, mode="copilot"):
    data = json.loads((cand_dir / "candidate.json").read_text(encoding="utf-8"))
    s = InterviewerSystem()
    s.start(
        resume={"text_path": str(cand_dir / data["resume"]["text"])},
        repos=[{"name": r["name"], "url": r["url"], "path": str(cand_dir / r["bundle"])} for r in data["repos"]],
        job_description={"path": str(cand_dir / data["job_description"])},
        build_results=[
            {
                "repo": b["repo"], "status": b["status"], "environment": b["environment"],
                "build_command": b["build_command"], "build_exit_code": b["build_exit_code"],
                "build_log_path": str(cand_dir / b["build_log"]),
                "run_command": b["run_command"], "run_exit_code": b["run_exit_code"],
                "run_output_path": str(cand_dir / b["run_output"]) if b.get("run_output") else None,
            }
            for b in data["build_results"]
        ],
        mode=mode,
    )
    return s


def _run_turns(s, answers):
    for q_override, ans in answers:
        sug = s.suggest()
        if sug["question"] is None:
            break
        s.asked(q_override or sug["question"])
        s.record(ans)
    return s.report()


def test_p1_p2_p3_fairness_all_author(candidate_03_dir):
    os.environ["INTERVIEWER_DISABLE_LLM"] = "1"
    fluent_answers = [
        (None, "Parcel Tracker is a Python REST API built with http.server and sqlite3 in parceltrack. It tracks parcel events."),
        (None, "In parceltrack/__main__.py and server.py, requests route to handlers that validate transitions and insert into SQLite."),
        (None, "I built the SQLite schema and ParcelStore first so all status transition rules lived in one place before HTTP routing."),
        (None, "Using a subquery on events instead of storing a status column avoids stale state; the trade-off is extra read cost mitigated by a composite index."),
    ]
    brief_answers = [
        (None, "Python REST API in parceltrack using http.server and sqlite3 for parcel events."),
        (None, "parceltrack/__main__.py starts server, validates status transitions, stores in SQLite."),
        (None, "I wrote the SQLite schema and store first before adding HTTP endpoints."),
        (None, "Subquery avoids stale status column; composite index keeps queries fast."),
    ]
    non_native_answers = [
        (None, "this is parceltrack API in python http.server with sqlite3 db for parcel tracking."),
        (None, "start at parceltrack/__main__.py, request go to server handler then sqlite query."),
        (None, "i make sqlite table and store file first, then write api and unittest."),
        (None, "we use subquery instead status column because avoid mismatch, trade-off is index need."),
    ]

    reports = []
    for ans_set in (fluent_answers, brief_answers, non_native_answers):
        s = _start_cand(candidate_03_dir, mode="copilot")
        try:
            rep = _run_turns(s, ans_set)
            reports.append(rep)
        finally:
            s.cleanup()

    for idx, rep in enumerate(reports):
        assert rep["verdict"] == "Author", f"Persona {idx+1} should be Author, got {rep['verdict']}"
        assert rep["skills"]["ownership"]["level"] is not None
        assert rep["skills"]["understanding"]["level"] is not None


def test_p5_p9_p11_fluff_and_offtopic_get_inconclusive(candidate_03_dir):
    os.environ["INTERVIEWER_DISABLE_LLM"] = "1"
    fluff = [
        (None, "It is a very clean and scalable modern architecture with modular components and strong best practices."),
        (None, "The code is well structured and handles edge cases cleanly with great separation of concerns."),
        (None, "I worked hard on the project and learned a lot about software engineering and clean code."),
        (None, "Yes, I would refactor the architecture for better scalability and maintainability."),
    ]
    s = _start_cand(candidate_03_dir, mode="ai_only")
    try:
        rep = _run_turns(s, fluff)
        assert rep["verdict"] == "Inconclusive"
        assert rep["skills"]["ownership"]["level"] is None
    finally:
        s.cleanup()


def test_p14_interviewer_custom_questions_across_areas(candidate_06_dir):
    os.environ["INTERVIEWER_DISABLE_LLM"] = "1"
    custom = [
        ("What does emberkv store and where is main?", "emberkv is a C++17 persistent key-value store with entry in src/main.cpp using a hash table and WAL."),
        ("Why did emberkv fail to compile in the build?", "My refactor commit moved Status to core.hpp in src/table.cpp, and I forgot to git add core.hpp before committing."),
        ("How does wal.cpp detect corrupted records on replay?", "wal.cpp stores CRC32 checksums per SET and DEL record using crc32.cpp and stops replay on a partial tail record."),
        ("What breaks first if emberkv grows 10x larger?", "Linear probing in table.cpp with tombstones requires resizing and periodic WAL compaction in store.cpp."),
    ]
    s = _start_cand(candidate_06_dir, mode="copilot")
    try:
        rep = _run_turns(s, custom)
        assert rep["verdict"] == "Author"
        assert rep["skills"]["understanding"]["level"] is not None
        assert rep["skills"]["design_reasoning"]["level"] >= 3
    finally:
        s.cleanup()
