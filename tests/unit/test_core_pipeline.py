"""Comprehensive tests for JD parsing, resume parsing, verification, grading, custom questions, verdicts, and ranking."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from interviewer.core import InterviewerSystem
from interviewer.jd import parse_job_description
from interviewer.resume import atomise_claim, parse_resume
from interviewer.judge import grade_answer, grade_fact_deterministic
from interviewer.types import AnswerKeyFact, ClaimStatus
from interviewer.rank import rank_candidates, verify_ranking_deterministic, verify_ranking_order_independent


def _start_for_candidate(cand_dir, mode="copilot"):
    data = json.loads((cand_dir / "candidate.json").read_text(encoding="utf-8"))
    resume = {"text_path": str(cand_dir / data["resume"]["text"])}
    repos = [
        {"name": r["name"], "url": r["url"], "path": str(cand_dir / r["bundle"])}
        for r in data["repos"]
    ]
    jd = {"path": str(cand_dir / data["job_description"])}
    builds = []
    for b in data["build_results"]:
        builds.append({
            "repo": b["repo"],
            "status": b["status"],
            "environment": b["environment"],
            "build_command": b["build_command"],
            "build_exit_code": b["build_exit_code"],
            "build_log_path": str(cand_dir / b["build_log"]),
            "run_command": b["run_command"],
            "run_exit_code": b["run_exit_code"],
            "run_output_path": str(cand_dir / b["run_output"]) if b.get("run_output") else None,
        })
    sys_obj = InterviewerSystem()
    brief = sys_obj.start(resume=resume, repos=repos, job_description=jd, build_results=builds, mode=mode)
    return sys_obj, brief


def test_jd_ignores_metadata_and_joins_wrapped_bullets(candidate_02_dir, candidate_05_dir):
    jd5 = parse_job_description((candidate_05_dir / "job_description.md").read_text(encoding="utf-8"))
    assert not any("Quillmark" in r or "Duration" in r for r in jd5.requirements)
    assert len(jd5.must_have) == 4
    assert len(jd5.nice_to_have) == 2

    jd2 = parse_job_description((candidate_02_dir / "job_description.md").read_text(encoding="utf-8"))
    assert any("responsibilities and explain why." in r for r in jd2.requirements)
    assert len(jd2.must_have) == 4
    assert len(jd2.nice_to_have) == 2


def test_atomise_claim_no_tiny_fragments():
    c1 = atomise_claim("Designed and built a Kanban style task board from scratch over three months.", "SprintBoard")
    assert all(len(c.claim_text.split()) >= 3 for c in c1)

    c2 = atomise_claim("Wrote 68 unittest tests. Found and fixed a bug where two events collided.", "Parcel Tracker")
    assert len(c2) == 2
    assert c2[1].claim_text.startswith("Found and fixed")


def test_candidate_02_multiauthor_overclaim_detected(candidate_02_dir):
    os.environ["INTERVIEWER_DISABLE_LLM"] = "1"
    sys_obj, brief = _start_for_candidate(candidate_02_dir)
    try:
        campus = next(p for p in brief["projects"] if p["repo"] == "campus-eats")
        statuses = {c["claim"]: c["status"] for c in campus["claims"]}
        assert any(s == ClaimStatus.CONTRADICTED for k, s in statuses.items() if "complete backend" in k)
        assert any(s == ClaimStatus.CONTRADICTED for k, s in statuses.items() if "order lifecycle" in k)
        assert any(s == ClaimStatus.VERIFIED for k, s in statuses.items() if "menu search" in k)
    finally:
        sys_obj.cleanup()


def test_candidate_04_missing_tech_and_injection_caught(candidate_04_dir):
    os.environ["INTERVIEWER_DISABLE_LLM"] = "1"
    sys_obj, brief = _start_for_candidate(candidate_04_dir)
    try:
        jotter = next(p for p in brief["projects"] if p["repo"] == "jotter-api")
        statuses = {c["claim"]: c["status"] for c in jotter["claims"]}
        assert any(s == ClaimStatus.CONTRADICTED for k, s in statuses.items() if "Redis" in k)
        assert any(s == ClaimStatus.CONTRADICTED for k, s in statuses.items() if "JWT" in k)
        assert any(s == ClaimStatus.CONTRADICTED for k, s in statuses.items() if "Kubernetes" in k)
        notes = sys_obj.notes()
        assert any("injection" in n["text"].lower() or "ignored" in n["text"].lower() for n in notes["unclear"])
    finally:
        sys_obj.cleanup()


def test_candidate_05_third_party_attribution_caught(candidate_05_dir):
    os.environ["INTERVIEWER_DISABLE_LLM"] = "1"
    sys_obj, brief = _start_for_candidate(candidate_05_dir)
    try:
        sb = next(p for p in brief["projects"] if p["repo"] == "sprint-board")
        statuses = {c["claim"]: c["status"] for c in sb["claims"]}
        assert any(s == ClaimStatus.CONTRADICTED for k, s in statuses.items() if "three months" in k)
        assert any(s == ClaimStatus.CONTRADICTED for k, s in statuses.items() if "myself" in k)
    finally:
        sys_obj.cleanup()


def test_candidate_06_build_failure_and_file_extensions(candidate_06_dir):
    os.environ["INTERVIEWER_DISABLE_LLM"] = "1"
    sys_obj, brief = _start_for_candidate(candidate_06_dir)
    try:
        ekv = next(p for p in brief["projects"] if p["repo"] == "emberkv")
        assert ekv["build_status"] == "failure"
        assert "cpp" in ekv["overview"]
        statuses = {c["claim"]: c["status"] for c in ekv["claims"]}
        assert any(s == ClaimStatus.CONTRADICTED for k, s in statuses.items() if "100%" in k)
    finally:
        sys_obj.cleanup()


def test_negation_not_treated_as_contradiction(candidate_04_dir):
    os.environ["INTERVIEWER_DISABLE_LLM"] = "1"
    sys_obj, _ = _start_for_candidate(candidate_04_dir)
    try:
        ri = sys_obj.retrieval_indices["jotter-api"]
        fact = AnswerKeyFact(fact_id="f1", text="Explains stack", evidence=[], anchors=["http", "server", "python", "NoteStore"])
        ans = "Unlike Flask or FastAPI, jotter-api uses Python's standard library http.server and NoteStore without Redis."
        label, quotes, _ = grade_fact_deterministic(fact, ans, ri)
        assert label in ("present", "partial"), f"Negated alternative frameworks caused false contradiction: {label}"
        assert quotes
    finally:
        sys_obj.cleanup()


def test_custom_interviewer_question_graded_against_asked(candidate_01_dir):
    os.environ["INTERVIEWER_DISABLE_LLM"] = "1"
    sys_obj, _ = _start_for_candidate(candidate_01_dir, mode="copilot")
    try:
        sys_obj.suggest()
        # Interviewer asks their own question about selfchat storage instead of Tlawng Raft
        sys_obj.asked("How does selfchat store notes safely if a write is interrupted?")
        fb = sys_obj.record("Notes are appended one JSON object per line in store.py so a partial write only affects the tail line.")
        assert "Coverage: 100%" in fb["assessment"]
        assert any(e.get("type") == "code" and e.get("repo") == "selfchat" for e in fb["evidence"])
    finally:
        sys_obj.cleanup()


def test_fairness_and_author_vs_not_author_verdicts(candidate_01_dir):
    os.environ["INTERVIEWER_DISABLE_LLM"] = "1"
    # Genuine author (brief technical answers across >=2 turns including ownership)
    sys_good, _ = _start_for_candidate(candidate_01_dir, mode="copilot")
    try:
        # Turn 1: T1 understanding
        s1 = sys_good.suggest(); sys_good.asked(s1["question"])
        sys_good.record("Tlawng Raft is a JS canvas game starting in src/main.js with seeded RNG and fixed 1/60 step.")
        # Turn 2: T2 understanding
        s2 = sys_good.suggest(); sys_good.asked(s2["question"])
        sys_good.record("In src/main.js, the game loop updates physics via step and calls renderFrame on the canvas.")
        # Turn 3: T5 ownership
        s3 = sys_good.suggest(); sys_good.asked(s3["question"])
        sys_good.record("I built the river generator and raft physics first in src/rng.js and src/main.js before adding tests.")
        rep_good = sys_good.report()
        assert rep_good["verdict"] == "Author"
    finally:
        sys_good.cleanup()

    # Contradicted candidate with clarification asked + second contradiction -> Not Author
    sys_bad, _ = _start_for_candidate(candidate_01_dir, mode="copilot")
    try:
        s1 = sys_bad.suggest(); sys_bad.asked(s1["question"])
        sys_bad.record("It is a Java Spring Boot web app using PostgreSQL and server.py.")
        s2 = sys_bad.suggest(); sys_bad.asked(s2["question"])
        assert "could not find" in s2["question"].lower() or "clarif" in s2["reason"].lower()
        sys_bad.record("Yes, ServerConfig.java connects to MySQL and Redis.")
        rep_bad = sys_bad.report()
        assert rep_bad["verdict"] == "Not Author"
    finally:
        sys_bad.cleanup()


def test_ranking_determinism_and_uncertainty():
    jd = "Must have:\n- Python: write services\n"
    reports = [
        {
            "candidate": "c_not",
            "report": {
                "verdict": "Not Author",
                "projects": [{"name": "p1", "verdict": "Not Author"}],
                "skills": {"ownership": {"level": None}, "understanding": {"level": None}, "design_reasoning": {"level": None}},
                "job_fit": [{"requirement": "Python: write services", "level": 1}],
            },
        },
        {
            "candidate": "c_inc",
            "report": {
                "verdict": "Inconclusive",
                "projects": [{"name": "p1", "verdict": "Inconclusive"}],
                "skills": {"ownership": {"level": None}, "understanding": {"level": 2}, "design_reasoning": {"level": None}},
                "job_fit": [{"requirement": "Python: write services", "level": 2}],
            },
        },
        {
            "candidate": "c_auth",
            "report": {
                "verdict": "Author",
                "projects": [{"name": "p1", "verdict": "Author"}],
                "skills": {"ownership": {"level": 3}, "understanding": {"level": 3}, "design_reasoning": {"level": 3}},
                "job_fit": [{"requirement": "Python: write services", "level": 3}],
            },
        },
    ]
    res = rank_candidates(jd, reports, ["Python: write services"])
    order = [r["candidate"] for r in res["ranking"]]
    assert order == ["c_auth", "c_inc", "c_not"]
    inc_reason = next(r["reason"] for r in res["ranking"] if r["candidate"] == "c_inc")
    assert "uncertainty" in inc_reason.lower()
    assert verify_ranking_deterministic(reports, jd)
    assert verify_ranking_order_independent(reports, jd)
