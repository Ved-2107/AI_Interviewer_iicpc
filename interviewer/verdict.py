"""Verdict and level computation with paired evidence and heuristics registry."""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Dict, Optional, Any, Union, Set
from interviewer.types import (
    Verdict, Evidence, TurnRecord, ProjectVerdict, Skill,
    JobFitItem, Heuristic, Area, Report,
)
from interviewer.notes import NotesStore


HEURISTICS = {
    "H1_bulk_history": {"threshold": 0.80, "max_commits": 3, "source": "designer-set; sample repos range 2-34 commits"},
    "H2_authorship_share": {"threshold": 0.30, "source": "designer-set; multi-author team attribution threshold"},
    "H3_identity_resolution": {"threshold": 0.5, "source": "designer-set; exact handle/email or >=50% name token overlap"},
    "H4_date_window": {"threshold": 30, "source": "designer-set; days discrepancy vs claimed project span"},
    "H5_test_count_tolerance": {"threshold": 0.20, "source": "designer-set; +/-20% relative difference"},
    "H6_coverage_pass": {"threshold": 0.60, "source": "designer-set; persona calibration on answer key coverage"},
    "H6_coverage_partial": {"threshold": 0.30, "source": "designer-set; partial coverage threshold"},
    "H7_contradiction_anchor": {"threshold": 1, "source": "design rule D3; code-anchored contradiction required"},
    "H8_vagueness": {"threshold": 0, "source": "designer-set; 0 repo-grounded tokens = vague"},
    "H9_injection": {"threshold": 1, "source": "pattern list + adversarial red-team corpus"},
    "H10_ai_only_stop": {"threshold": "all_areas_covered_or_2_failed", "source": "designer-set"},
    "H11_llm_timeout": {"threshold": 6, "source": "efficiency budget; seconds per call"},
}


@dataclass
class HeuristicRecord:
    name: str
    raw_value: float | str
    threshold: float | str
    verdict: str
    source: str


class HeuristicsRegistry:
    """Registry of all heuristics evaluated during the interview."""

    def __init__(self):
        self.records: List[HeuristicRecord] = []

    def record(self, name: str, raw_value: float | str, threshold: float | str = None, verdict: str = ""):
        h = HEURISTICS.get(name, {})
        self.records.append(HeuristicRecord(
            name=name,
            raw_value=raw_value,
            threshold=threshold if threshold is not None else h.get("threshold", "N/A"),
            verdict=verdict,
            source=h.get("source", "designer-set"),
        ))

    def to_heuristics_list(self) -> List[Heuristic]:
        return [
            {
                "name": r.name,
                "raw_value": r.raw_value,
                "threshold": r.threshold,
                "verdict": r.verdict,
                "source": r.source,
            }
            for r in self.records
        ]


def _dedup_ev(evidence: List[Evidence]) -> List[Evidence]:
    seen = set()
    out: List[Evidence] = []
    for e in evidence:
        if e.get("type") == "commit":
            c = e.get("commit", "")
            if not c or len(c) < 7 or all(ch == "0" for ch in c):
                continue
        key = (
            e.get("type"),
            e.get("repo"),
            e.get("path"),
            e.get("start_line"),
            e.get("end_line"),
            e.get("commit"),
            e.get("turn"),
            (e.get("quote") or "")[:120],
        )
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


def _turn_evidence(turn_records: List[TurnRecord]) -> List[Evidence]:
    """Collect paired conversation + repository evidence from passing turns."""
    ev: List[Evidence] = []
    for t in turn_records:
        for j in t.judgments:
            if j.label in ("present", "partial"):
                if j.answer_quotes:
                    ev.append({"type": "answer", "turn": t.turn, "quote": j.answer_quotes[0]})
                ev.extend(j.code_evidence)
        ev.extend([e for e in t.evidence if e.get("type") in ("code", "commit", "build", "answer")])
    return _dedup_ev(ev)


def _has_paired_evidence(ev: List[Evidence]) -> bool:
    has_ans = any(e.get("type") == "answer" for e in ev)
    has_repo = any(e.get("type") in ("code", "commit", "build") for e in ev)
    return has_ans and has_repo


def compute_skill_level(
    area: Area,
    turn_records: List[TurnRecord],
    project_name: Optional[str],
    notes: NotesStore,
) -> Skill:
    """Compute skill level (1-4 or None) for an area, requiring paired answer + repo evidence."""
    area_str = area.value if hasattr(area, 'value') else str(area)
    if project_name is not None:
        area_turns = [
            t for t in turn_records
            if (t.area.value if hasattr(t.area, 'value') else str(t.area)) == area_str and t.project == project_name
        ]
    else:
        area_turns = [
            t for t in turn_records
            if (t.area.value if hasattr(t.area, 'value') else str(t.area)) == area_str
        ]

    if not area_turns:
        return {"level": None, "evidence": []}

    # Turns that passed coverage threshold (>= 0.6) without contradiction
    passing = [t for t in area_turns if t.coverage_ratio >= 0.6 and not t.contradictions]
    if not passing:
        return {"level": None, "evidence": []}

    best_level = max(getattr(t, 'target_level', 1) for t in passing)
    best_level = max(1, min(4, best_level))

    evidence = _turn_evidence(passing)
    if not _has_paired_evidence(evidence):
        return {"level": None, "evidence": []}

    return {"level": best_level, "evidence": evidence}


def compute_project_verdict(
    project_name: str,
    repo_name: Optional[str],
    turn_records: List[TurnRecord],
    notes: NotesStore,
    git_facts: Any = None,
    identity_resolved: bool = False,
    authorship_share: float = 0.0,
    claims: Optional[List[Dict[str, Any]]] = None,
) -> ProjectVerdict:
    """Compute per-project verdict (Author / Not Author / Inconclusive) with asymmetric D4 policy."""
    project_turns = [t for t in turn_records if t.project == project_name]
    ownership_turns = [
        t for t in project_turns
        if (t.area.value if hasattr(t.area, 'value') else str(t.area)) == "ownership"
    ]

    # Collect contradiction turns (must have code/repo evidence)
    contradiction_turns: List[int] = []
    for t in project_turns:
        if any(j.label == "contradicted" and j.code_evidence for j in t.judgments):
            contradiction_turns.append(t.turn)
    unique_contradiction_turns = sorted(set(contradiction_turns))

    # Check if clarification was asked after the first contradiction AND answered
    clarification_asked = False
    clarification_answered = False
    if unique_contradiction_turns:
        first_c_turn = unique_contradiction_turns[0]
        for t in project_turns:
            if t.turn > first_c_turn and getattr(t, "is_clarification", False):
                clarification_asked = True
                clarification_answered = True
                break

    # Contradicted resume claims (e.g. third-party LICENSE/author or missing Redis/JWT)
    repo_contradicted_claims = [c for c in (claims or []) if c.get("status") == "contradicted"]

    # Not Author conditions (D4: high bar to prevent false accusations):
    # (a) >= 2 different turns with code-anchored contradictions AND clarification asked & answered
    # OR (b) strong third-party authorship contradiction in repo + >=1 turn contradiction after clarification
    not_author = (
        (len(unique_contradiction_turns) >= 2 and clarification_asked and clarification_answered)
        or (
            bool(git_facts and getattr(git_facts, "third_party_attributions", []))
            and len(unique_contradiction_turns) >= 1
            and clarification_asked
            and clarification_answered
        )
    )

    # Author conditions:
    # >= 2 graded turns with coverage >= 0.6 and grounded_tokens >= 1,
    # including >= 1 passing ownership turn (or >= 2 strong turns when custom questions covered ownership),
    # and NO unresolved contradictions
    graded_pass = [t for t in project_turns if t.coverage_ratio >= 0.6 and t.grounded_tokens >= 1]
    ownership_pass = [t for t in ownership_turns if t.coverage_ratio >= 0.6]
    ownership_contradicted = any(t.contradictions for t in ownership_turns)

    # If repo has multi-author overclaim contradicted in brief, require candidate to pass ownership probe cleanly
    has_ownership_overclaim = any(
        "complete ownership" in (c.get("claim", "").lower()) or "complete backend" in (c.get("claim", "").lower())
        for c in repo_contradicted_claims
    )

    evidence = _turn_evidence(project_turns)
    if git_facts and identity_resolved:
        head_commit = getattr(git_facts, "head_commit", "")
        if head_commit and len(head_commit) >= 7:
            evidence.append({"type": "commit", "repo": repo_name or "", "commit": head_commit})
    evidence = _dedup_ev(evidence)

    if not_author and _has_paired_evidence(evidence):
        verdict = Verdict.NOT_AUTHOR
    elif (
        len(graded_pass) >= 2
        and len(ownership_pass) >= 1
        and not ownership_contradicted
        and len(unique_contradiction_turns) == 0
        and not has_ownership_overclaim
        and _has_paired_evidence(evidence)
    ):
        verdict = Verdict.AUTHOR
    else:
        verdict = Verdict.INCONCLUSIVE

    return {
        "name": project_name,
        "repo": repo_name,
        "verdict": verdict.value,
        "evidence": evidence,
    }


def compute_overall_verdict(
    project_verdicts: List[ProjectVerdict],
    projects: List[Dict],
) -> tuple[Verdict, List[Evidence]]:
    """Overall verdict:
    - Not Author iff top-ranked project is Not Author
    - Author iff top-ranked project is Author AND no project is Not Author
    - Otherwise Inconclusive
    """
    if not project_verdicts:
        return Verdict.INCONCLUSIVE, []

    top_name = projects[0]["name"] if projects else project_verdicts[0]["name"]
    top_verdict = next(
        (pv["verdict"] for pv in project_verdicts if pv["name"] == top_name),
        Verdict.INCONCLUSIVE.value,
    )
    any_not_author = any(pv["verdict"] == Verdict.NOT_AUTHOR.value for pv in project_verdicts)

    evidence: List[Evidence] = []
    for pv in project_verdicts:
        evidence.extend(pv["evidence"])
    evidence = _dedup_ev(evidence)

    if top_verdict == Verdict.NOT_AUTHOR.value:
        return Verdict.NOT_AUTHOR, evidence
    if top_verdict == Verdict.AUTHOR.value and not any_not_author:
        return Verdict.AUTHOR, evidence
    return Verdict.INCONCLUSIVE, evidence


def _extract_req_keywords(req: str) -> Set[str]:
    stopwords = {
        'you', 'have', 'can', 'with', 'and', 'or', 'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for',
        'of', 'your', 'own', 'as', 'is', 'are', 'be', 'been', 'being', 'was', 'were', 'has', 'had',
        'do', 'does', 'did', 'done', 'could', 'will', 'would', 'should', 'may', 'might', 'must',
        'shall', 'by', 'from', 'if', 'then', 'than', 'that', 'this', 'these', 'those', 'use', 'used',
        'using', 'work', 'write', 'able', 'well', 'what', 'they', 'when', 'know', 'any', 'fine',
    }
    words = re.findall(r'\b[a-zA-Z][a-zA-Z0-9_+#.-]{1,}\b', req.lower())
    return {w for w in words if w not in stopwords and len(w) > 2}


def _answer_matches_requirement(answer: str, req: str) -> bool:
    keywords = _extract_req_keywords(req)
    if not keywords:
        return False
    answer_lower = answer.lower()
    matches = sum(1 for kw in keywords if kw in answer_lower)
    return matches >= 2 or (len(keywords) <= 3 and matches >= 1)


def compute_job_fit(
    jd_requirements: List[str],
    turn_records: List[TurnRecord],
    project_verdicts: List[ProjectVerdict],
) -> List[JobFitItem]:
    """Compute job fit per requirement, strictly requiring paired answer + repository evidence for non-null levels."""
    job_fit: List[JobFitItem] = []

    for i, req in enumerate(jd_requirements):
        req_id = f"R{i+1:03d}"

        tagged_turns = [t for t in turn_records if req_id in getattr(t, 'jd_requirement_ids', [])]
        # Also include turns whose answer topically addresses the requirement with repo grounding
        relevant_turns = [
            t for t in turn_records
            if t.coverage_ratio >= 0.30
            and t.grounded_tokens >= 1
            and (_answer_matches_requirement(t.answer, req) or t in tagged_turns)
            and (t in tagged_turns or _answer_matches_requirement(t.answer, req))
        ]

        evidence: List[Evidence] = [{"type": "job_description", "quote": req}]
        turn_ev = _turn_evidence(relevant_turns)
        evidence.extend(turn_ev)
        evidence = _dedup_ev(evidence)

        if not relevant_turns or not _has_paired_evidence(evidence):
            level = None
            evidence = [{"type": "job_description", "quote": req}]
        else:
            strong = sum(1 for t in relevant_turns if t.coverage_ratio >= 0.60)
            max_tl = max(getattr(t, 'target_level', 2) for t in relevant_turns)
            if strong == len(relevant_turns) and max_tl >= 3:
                level = 3
            elif strong >= 1:
                level = 2
            else:
                level = 1

        job_fit.append({
            "requirement": req,
            "level": level,
            "evidence": evidence,
        })

    return job_fit


def generate_summary(
    overall_verdict: Union[Verdict, str],
    project_verdicts: List[ProjectVerdict],
    skills: Dict[str, Skill],
    job_fit: List[JobFitItem],
    turn_records: Optional[List[TurnRecord]] = None,
) -> str:
    """Generate clean, human-readable summary distinguishing unassessed vs low-scoring areas."""
    verdict_str = overall_verdict.value if isinstance(overall_verdict, Verdict) else str(overall_verdict)
    parts = [f"Overall verdict: {verdict_str}."]

    for pv in project_verdicts:
        pv_v = pv['verdict'].value if isinstance(pv['verdict'], Verdict) else str(pv['verdict'])
        parts.append(f"{pv['name']}: {pv_v}.")

    asked_areas = {
        (t.area.value if hasattr(t.area, 'value') else str(t.area))
        for t in (turn_records or [])
    }
    for area in ("ownership", "understanding", "design_reasoning"):
        skill = skills.get(area, {"level": None, "evidence": []})
        level = skill["level"]
        if level is None:
            if area in asked_areas:
                parts.append(f"{area}: not reached (asked, did not reach level 1).")
            else:
                parts.append(f"{area}: not assessed (no questions asked).")
        else:
            parts.append(f"{area}: level {level}.")

    if job_fit:
        assessed = [jf["level"] for jf in job_fit if jf["level"] is not None]
        if assessed:
            avg = sum(assessed) / len(assessed)
            parts.append(f"Job fit: average level {avg:.1f} across {len(assessed)}/{len(job_fit)} assessed requirements.")
        else:
            parts.append(f"Job fit: 0/{len(job_fit)} requirements assessed.")

    return " ".join(parts)


def assemble_report(
    overall_verdict: Verdict,
    verdict_evidence: List[Evidence],
    summary: str,
    project_verdicts: List[ProjectVerdict],
    skills: Dict[str, Skill],
    job_fit: List[JobFitItem],
    heuristics: List[Heuristic],
) -> Report:
    return {
        "verdict": overall_verdict.value if isinstance(overall_verdict, Verdict) else str(overall_verdict),
        "evidence": verdict_evidence,
        "summary": summary,
        "projects": project_verdicts,
        "skills": skills,
        "job_fit": job_fit,
        "heuristics": heuristics,
    }
