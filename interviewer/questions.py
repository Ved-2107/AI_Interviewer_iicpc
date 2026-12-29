"""Question templates and instantiation preserving repository evidence."""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Dict, Any
from interviewer.types import QuestionPlan, AnswerKeyFact, Area
from interviewer.plan import cap_question


@dataclass
class QuestionTemplate:
    template_id: str
    area: Area
    target_level: int
    pattern: str
    answer_key_template: List[Dict[str, Any]]


TEMPLATES = {
    "T1_what": QuestionTemplate(
        template_id="T1_what",
        area=Area.UNDERSTANDING,
        target_level=1,
        pattern="In a few sentences, what does {project} do and where does execution start?",
        answer_key_template=[
            {"fact_id": "purpose", "text": "Candidate describes the project's main purpose", "anchors": ["purpose", "function", "does", "project"]},
            {"fact_id": "entrypoint", "text": "Candidate identifies main entrypoint", "anchors": ["main", "entry", "start", "run"]},
        ],
    ),
    "T1_what_alt": QuestionTemplate(
        template_id="T1_what_alt",
        area=Area.UNDERSTANDING,
        target_level=1,
        pattern="What is the main purpose of {project}?",
        answer_key_template=[
            {"fact_id": "purpose", "text": "Candidate describes the project's main purpose", "anchors": ["purpose", "function", "does", "project"]},
        ],
    ),
    "T2_how": QuestionTemplate(
        template_id="T2_how",
        area=Area.UNDERSTANDING,
        target_level=2,
        pattern="Walk me through the core flow of {project} starting from {focus}, step by step?",
        answer_key_template=[
            {"fact_id": "flow", "text": "Candidate traces data/control flow", "anchors": ["flow", "process", "handle", "call", "function", "step"]},
            {"fact_id": "components", "text": "Candidate names key modules/functions", "anchors": ["module", "function", "class", "component"]},
        ],
    ),
    "T2_how_alt": QuestionTemplate(
        template_id="T2_how_alt",
        area=Area.UNDERSTANDING,
        target_level=2,
        pattern="How does {project} handle {focus} internally?",
        answer_key_template=[
            {"fact_id": "flow", "text": "Candidate traces data/control flow", "anchors": ["flow", "process", "handle", "call", "function", "step"]},
        ],
    ),
    "T3_why": QuestionTemplate(
        template_id="T3_why",
        area=Area.DESIGN_REASONING,
        target_level=3,
        pattern="In {project}, why did you choose {focus} instead of an alternative, and what was the trade-off?",
        answer_key_template=[
            {"fact_id": "tradeoff", "text": "Candidate explains a trade-off and alternative", "anchors": ["tradeoff", "trade-off", "instead", "alternative", "chose", "decided", "because", "reason"]},
            {"fact_id": "history", "text": "Candidate references commit history or design evolution", "anchors": ["commit", "changed", "refactor", "rewrite", "switched", "replaced"]},
        ],
    ),
    "T4_adapt": QuestionTemplate(
        template_id="T4_adapt",
        area=Area.DESIGN_REASONING,
        target_level=4,
        pattern="If {focus} became a requirement for {project}, what bottleneck would break first and what code would you change?",
        answer_key_template=[
            {"fact_id": "bottleneck", "text": "Candidate identifies current bottleneck", "anchors": ["bottleneck", "limit", "scale", "performance", "memory", "cpu", "io"]},
            {"fact_id": "changes", "text": "Candidate describes specific changes needed", "anchors": ["change", "modify", "refactor", "replace", "add", "new", "implement"]},
            {"fact_id": "tradeoff", "text": "Candidate explains trade-offs of changes", "anchors": ["tradeoff", "trade-off", "cost", "benefit", "complexity"]},
        ],
    ),
    "T5_ownership": QuestionTemplate(
        template_id="T5_ownership",
        area=Area.OWNERSHIP,
        target_level=2,
        pattern="Walk me through how you implemented and verified '{focus}' in {project}.",
        answer_key_template=[
            {"fact_id": "personal", "text": "Candidate gives personal account", "anchors": ["i ", "my ", "me ", "we ", "built", "wrote", "implemented", "fixed", "debugged"]},
            {"fact_id": "specifics", "text": "Candidate provides specifics matching history", "anchors": ["commit", "change", "line", "function", "file", "module", "bug"]},
        ],
    ),
    "T5_ownership_alt": QuestionTemplate(
        template_id="T5_ownership_alt",
        area=Area.OWNERSHIP,
        target_level=2,
        pattern="Which part of {project} took you the longest to write or debug, and why?",
        answer_key_template=[
            {"fact_id": "personal", "text": "Candidate gives personal account", "anchors": ["i ", "my ", "me ", "we ", "built", "wrote", "implemented", "fixed", "spent", "time"]},
            {"fact_id": "specifics", "text": "Candidate provides specifics matching history", "anchors": ["commit", "change", "line", "function", "file", "module", "hard", "difficult"]},
        ],
    ),
    "T5_ownership_first": QuestionTemplate(
        template_id="T5_ownership_first",
        area=Area.OWNERSHIP,
        target_level=2,
        pattern="What did you build first in {project} and why did you start there?",
        answer_key_template=[
            {"fact_id": "personal", "text": "Candidate gives personal account", "anchors": ["i ", "my ", "me ", "first", "started", "began", "initial"]},
            {"fact_id": "specifics", "text": "Candidate provides specifics matching early commits", "anchors": ["commit", "initial", "first", "setup", "scaffold", "foundation"]},
        ],
    ),
    "T5_multiauthor": QuestionTemplate(
        template_id="T5_multiauthor",
        area=Area.OWNERSHIP,
        target_level=2,
        pattern="In {project}, git history shows multiple contributors; which exact files did you write yourself versus teammates?",
        answer_key_template=[
            {"fact_id": "personal", "text": "Candidate accurately identifies their own modules vs teammates' modules", "anchors": ["i ", "my ", "team", "wrote", "author", "module", "file"]},
            {"fact_id": "specifics", "text": "Candidate cites specific files/features they authored", "anchors": ["search", "notify", "menu", "order", "wallet", "module", "class", "commit"]},
        ],
    ),
    "T5_build_failure": QuestionTemplate(
        template_id="T5_build_failure",
        area=Area.OWNERSHIP,
        target_level=2,
        pattern="When building {project}, compilation fails with '{focus}'; why does that fail and how was the missing part structured?",
        answer_key_template=[
            {"fact_id": "personal", "text": "Candidate explains the cause of the build failure accurately", "anchors": ["header", "include", "missing", "refactor", "build", "compile", "file"]},
            {"fact_id": "specifics", "text": "Candidate names the missing file or symbols it contained", "anchors": ["status", "core", "hpp", "cpp", "makefile", "define", "commit"]},
        ],
    ),
    "T5_claim_probe": QuestionTemplate(
        template_id="T5_claim_probe",
        area=Area.OWNERSHIP,
        target_level=2,
        pattern="Your resume states '{focus}' for {project}, which is not evidenced in the repo; can you clarify where that lives?",
        answer_key_template=[
            {"fact_id": "personal", "text": "Candidate clarifies or reconciles the resume claim with the repo", "anchors": ["file", "repo", "commit", "implemented", "added", "removed", "local", "plan"]},
            {"fact_id": "specifics", "text": "Candidate points to actual files/code present in the repository", "anchors": ["module", "function", "class", "config", "dockerfile", "package"]},
        ],
    ),
    "T6_job_fit": QuestionTemplate(
        template_id="T6_job_fit",
        area=Area.JOB_FIT,
        target_level=2,
        pattern="The job requires {requirement}. Where in {project} does this requirement show up, and how is it handled?",
        answer_key_template=[
            {"fact_id": "implements", "text": "Candidate explains how project implements requirement", "anchors": []},
            {"fact_id": "evidence", "text": "Candidate points to specific code/design", "anchors": ["code", "implement", "handle", "support", "feature", "module"]},
        ],
    ),
    "T7_run_output": QuestionTemplate(
        template_id="T7_run_output",
        area=Area.UNDERSTANDING,
        target_level=1,
        pattern="When you run {project}, what output or test summary does it produce?",
        answer_key_template=[
            {"fact_id": "output", "text": "Candidate correctly describes program output", "anchors": ["print", "output", "log", "console", "stdout", "result", "test", "pass"]},
        ],
    ),
}


def extract_anchors(text: str) -> List[str]:
    stopwords = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
        'from', 'as', 'is', 'was', 'were', 'been', 'be', 'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'i', 'you', 'he', 'she',
        'it', 'we', 'they', 'my', 'your', 'his', 'her', 'its', 'our', 'their', 'this', 'that',
        'these', 'those', 'how', 'what', 'why', 'when', 'where', 'which', 'who',
    }
    words = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b', text.lower())
    return [w for w in words if w not in stopwords and len(w) > 2]


def instantiate_question(plan: QuestionPlan, llm_phrase: bool = False) -> tuple[str, List[AnswerKeyFact]]:
    """Instantiate a question from a plan while preserving plan.answer_key evidence and anchors."""
    template = TEMPLATES.get(plan.template_id)
    if not template:
        question = cap_question(f"Tell me about {plan.focus} in {plan.project}.")
        return question, list(plan.answer_key or [])

    if plan.template_id == "T6_job_fit":
        requirement_text = plan.focus.rstrip('. ')
        focus_text = ""
    else:
        requirement_text = "the requirement"
        focus_text = plan.focus

    question = cap_question(template.pattern.format(
        project=plan.project,
        focus=focus_text,
        requirement=requirement_text,
    ))

    # Preserve repository evidence and custom anchors already built by plan.py!
    existing = list(plan.answer_key or [])
    if existing:
        merged_key: List[AnswerKeyFact] = []
        for idx, fact in enumerate(existing):
            tpl_fact = template.answer_key_template[idx] if idx < len(template.answer_key_template) else None
            anchors = list(dict.fromkeys(list(fact.anchors or []) + (tpl_fact["anchors"] if tpl_fact else [])))
            if not anchors and plan.focus:
                anchors = extract_anchors(plan.focus)
            merged_key.append(AnswerKeyFact(
                fact_id=fact.fact_id,
                text=fact.text,
                evidence=list(fact.evidence or []),
                anchors=anchors,
            ))
        return question, merged_key

    answer_key = []
    for ak in template.answer_key_template:
        anchors = list(ak["anchors"]) or extract_anchors(plan.focus)
        answer_key.append(AnswerKeyFact(
            fact_id=f"{plan.template_id}_{ak['fact_id']}",
            text=ak["text"],
            evidence=[],
            anchors=anchors,
        ))
    return question, answer_key


def generate_follow_up(previous_question: str, previous_answer: str, plan: QuestionPlan, coverage_gaps: List[str]) -> str | None:
    if not coverage_gaps:
        return None
    gap_text = ", ".join(coverage_gaps[:2])
    templates = {
        Area.UNDERSTANDING: f"Can you trace {gap_text} in {plan.project} with concrete file or function names?",
        Area.DESIGN_REASONING: f"Why specifically {gap_text} in {plan.project}, and what alternatives exist?",
        Area.OWNERSHIP: f"Which specific files or commits show your work on {gap_text} in {plan.project}?",
        Area.JOB_FIT: f"Where in {plan.project}'s code is {gap_text} implemented?",
    }
    return templates.get(plan.area, f"Can you elaborate on {gap_text} in {plan.project}?")
