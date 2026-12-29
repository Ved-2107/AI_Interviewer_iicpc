"""Deterministic, evidence-grounded candidate ranking."""

from __future__ import annotations
from typing import List, Dict, Any
from interviewer.types import Report, Ranking


VERDICT_TIER = {
    "Author": 3,
    "Inconclusive": 2,
    "Not Author": 1,
}


def compute_weighted_job_fit(job_fit: List[Dict], must_have: List[str] = None) -> tuple[float, int, int]:
    """Return (weighted_avg_over_all_reqs, must_have_assessed, must_have_total)."""
    if not job_fit:
        return 0.0, 0, 0

    must_have_set = set(must_have) if must_have else set()
    total_score = 0.0
    total_weight = 0.0
    mh_assessed = 0
    mh_total = 0

    for jf in job_fit:
        req = jf.get("requirement", "")
        level = jf.get("level")
        is_must = req in must_have_set
        weight = 2.0 if is_must else 1.0
        total_weight += weight
        if is_must:
            mh_total += 1
        if level is not None:
            total_score += level * weight
            if is_must:
                mh_assessed += 1

    return (total_score / total_weight if total_weight > 0 else 0.0), mh_assessed, mh_total


def count_verified_evidence_areas(report: Report) -> int:
    """Count verified skill areas + author projects (invariant to answer length or extra projects)."""
    count = 0
    for pv in report.get("projects", []):
        if pv.get("verdict") == "Author":
            count += 1
    skills = report.get("skills", {})
    for area in ("ownership", "understanding", "design_reasoning"):
        if (skills.get(area) or {}).get("level") is not None:
            count += 1
    return count


def rank_candidates(
    job_description: str,
    reports: List[Dict[str, Any]],
    must_have_requirements: List[str] = None,
) -> Ranking:
    """Rank candidates deterministically from reports.

    Sort key:
    1. Verdict tier (Author > Inconclusive > Not Author)
    2. Ownership level
    3. Weighted job-fit score (must-have weight 2, nice-to-have weight 1; unassessed = 0)
    4. Design reasoning level
    5. Understanding level
    6. Verified evidence areas count
    7. Candidate ID (ascending tie-break)
    """
    ranked = []

    for entry in reports:
        candidate_id = entry["candidate"]
        report = entry["report"]

        verdict = report.get("verdict", "Inconclusive")
        verdict_score = VERDICT_TIER.get(verdict, 0)

        skills = report.get("skills", {})
        ownership_level = (skills.get("ownership") or {}).get("level") or 0
        design_level = (skills.get("design_reasoning") or {}).get("level") or 0
        understanding_level = (skills.get("understanding") or {}).get("level") or 0

        job_fit_list = report.get("job_fit", [])
        job_fit_score, mh_assessed, mh_total = compute_weighted_job_fit(job_fit_list, must_have_requirements)
        verified_areas = count_verified_evidence_areas(report)

        inconclusive_projects = [
            pv.get("name", "") for pv in report.get("projects", [])
            if pv.get("verdict") == "Inconclusive"
        ]
        missing_skills = [
            area for area in ("ownership", "understanding", "design_reasoning")
            if (skills.get(area) or {}).get("level") is None
        ]

        ranked.append({
            "candidate": candidate_id,
            "verdict": verdict,
            "verdict_score": verdict_score,
            "ownership_level": ownership_level,
            "job_fit_score": job_fit_score,
            "mh_assessed": mh_assessed,
            "mh_total": mh_total,
            "design_level": design_level,
            "understanding_level": understanding_level,
            "verified_areas": verified_areas,
            "inconclusive_projects": inconclusive_projects,
            "missing_skills": missing_skills,
        })

    ranked.sort(key=lambda x: (
        -x["verdict_score"],
        -x["ownership_level"],
        -x["job_fit_score"],
        -x["design_level"],
        -x["understanding_level"],
        -x["verified_areas"],
        x["candidate"],
    ))

    ranking = []
    for r in ranked:
        parts = [r["verdict"]]
        parts.append(f"ownership L{r['ownership_level']}" if r["ownership_level"] else "ownership unassessed")
        if r["mh_total"]:
            parts.append(f"job-fit {r['job_fit_score']:.2f} ({r['mh_assessed']}/{r['mh_total']} must-have)")
        else:
            parts.append(f"job-fit {r['job_fit_score']:.2f}")
        if r["design_level"]:
            parts.append(f"design L{r['design_level']}")
        if r["understanding_level"]:
            parts.append(f"understanding L{r['understanding_level']}")

        if r["verdict"] == "Inconclusive":
            uncertain_bits = []
            if r["inconclusive_projects"]:
                uncertain_bits.append("project(s): " + ", ".join(r["inconclusive_projects"][:2]))
            if r["missing_skills"]:
                uncertain_bits.append("unverified: " + ", ".join(r["missing_skills"]))
            detail = "; ".join(uncertain_bits) if uncertain_bits else "insufficient evidence"
            parts.append(f"uncertainty matters here ({detail})")

        reason = " | ".join(parts).replace("\n", " ")
        ranking.append({"candidate": r["candidate"], "reason": reason})

    return {"ranking": ranking}


def verify_ranking_deterministic(reports: List[Dict], job_description: str) -> bool:
    return rank_candidates(job_description, reports) == rank_candidates(job_description, reports)


def verify_ranking_order_independent(reports: List[Dict], job_description: str) -> bool:
    import random
    rank1 = rank_candidates(job_description, reports)
    shuffled = reports.copy()
    random.shuffle(shuffled)
    rank2 = rank_candidates(job_description, shuffled)
    return rank1 == rank2
