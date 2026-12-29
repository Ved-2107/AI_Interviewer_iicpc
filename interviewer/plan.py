"""Interview plan: budgets up to 10 code-grounded questions across 4 areas and handles custom interviewer questions."""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Dict, Optional
from interviewer.types import QuestionPlan, Area, ParsedJD, GitFacts, CodeMap, AnswerKeyFact, Evidence
from interviewer.repo import RetrievalIndex


MAX_QUESTION_LENGTH = 220

TEMPLATE_FAMILIES = {
    "T1_what": {"area": Area.UNDERSTANDING, "target_level": 1, "description": "What does the project do?"},
    "T2_how": {"area": Area.UNDERSTANDING, "target_level": 2, "description": "How does it work? (core flow trace)"},
    "T3_why": {"area": Area.DESIGN_REASONING, "target_level": 3, "description": "Why this design? (trade-offs)"},
    "T4_adapt": {"area": Area.DESIGN_REASONING, "target_level": 4, "description": "Adapt to new constraint"},
    "T5_ownership": {"area": Area.OWNERSHIP, "target_level": 2, "description": "Ownership & history probe"},
    "T6_job_fit": {"area": Area.JOB_FIT, "target_level": 2, "description": "Job fit requirement probe"},
    "T7_run_output": {"area": Area.UNDERSTANDING, "target_level": 1, "description": "Run output / build verification"},
}


@dataclass
class PlanContext:
    projects: List[Dict]
    jd: ParsedJD
    git_facts_map: Dict[str, GitFacts]
    code_maps: Dict[str, CodeMap]
    retrieval_indices: Dict[str, RetrievalIndex]
    build_infos: Dict[str, any]
    identity_resolved: Dict[str, bool]
    candidate_name: str = ""


def get_file_line_count(code_map: Optional[CodeMap], path: str) -> int:
    if not code_map:
        return 0
    counts = getattr(code_map, "file_line_counts", {}) or {}
    if path in counts:
        return counts[path]
    max_line = 0
    for chunk in code_map.chunks or []:
        if chunk.get("file") == path and chunk.get("end_line", 0) > max_line:
            max_line = chunk["end_line"]
    return max_line


def _safe_code_ev(repo: str, code_map: Optional[CodeMap], path: str, start: int = 1, end: int = 40) -> Optional[Evidence]:
    lc = get_file_line_count(code_map, path)
    if lc <= 0:
        return None
    s = max(1, min(start, lc))
    e = max(s, min(end, lc))
    return {"type": "code", "repo": repo, "path": path, "start_line": s, "end_line": e}


def _safe_commit_ev(repo: str, gf: Optional[GitFacts], commit: Optional[str] = None) -> Optional[Evidence]:
    c = commit or (gf.head_commit if gf else "")
    if c and len(c) >= 7:
        return {"type": "commit", "repo": repo, "commit": c}
    return None


def _clean_phrase(text: str, max_len: int = 60) -> str:
    text = re.sub(r'^(?:fix|refactor|feat|chore|docs|test|perf)\s*:\s*', '', text.strip(), flags=re.IGNORECASE)
    text = " ".join(text.split())
    if len(text) <= max_len:
        return text
    cut = text[:max_len]
    sp = cut.rfind(' ')
    if sp > max_len * 0.6:
        cut = cut[:sp]
    return cut.rstrip('.,:; ')


def cap_question(text: str) -> str:
    text = " ".join(text.strip().split())
    if text.endswith('?'):
        text = text[:-1]
    if len(text) <= MAX_QUESTION_LENGTH - 1:
        return text + '?'
    truncated = text[:MAX_QUESTION_LENGTH - 1]
    last_space = truncated.rfind(' ')
    if last_space > MAX_QUESTION_LENGTH * 0.7:
        truncated = truncated[:last_space]
    return truncated.rstrip('. ') + '?'


def cap_focus(text: str, max_len: int = 80) -> str:
    text = " ".join(text.strip().split())
    if len(text) <= max_len:
        return text
    truncated = text[:max_len]
    last_space = truncated.rfind(' ')
    if last_space > max_len * 0.7:
        truncated = truncated[:last_space]
    return truncated.rstrip('. ') + '...'


def extract_keywords(text: str) -> List[str]:
    stopwords = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
        'from', 'as', 'is', 'was', 'were', 'been', 'be', 'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'i', 'you', 'he', 'she',
        'it', 'we', 'they', 'my', 'your', 'his', 'her', 'its', 'our', 'their', 'this', 'that',
        'these', 'those', 'how', 'what', 'why', 'when', 'where', 'which', 'who', 'able',
    }
    words = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b', text.lower())
    return [w for w in words if w not in stopwords and len(w) > 2]


def _pick_source_file(code_map: Optional[CodeMap]) -> Optional[str]:
    if not code_map:
        return None
    if code_map.entrypoints:
        return code_map.entrypoints[0]
    for f in getattr(code_map, "file_paths", []) or []:
        if f.endswith(('.py', '.js', '.ts', '.java', '.cpp', '.cc', '.c', '.go', '.rs')):
            return f
    return (getattr(code_map, "file_paths", []) or [None])[0]


def _project_repo_anchors(project: Dict, ctx: PlanContext) -> List[str]:
    repo = project.get("repo")
    anchors: List[str] = []
    if repo and repo in ctx.code_maps:
        cm = ctx.code_maps[repo]
        for ep in (cm.entrypoints or [])[:2]:
            anchors.append(ep.lower())
            anchors.append(ep.split('/')[-1].lower())
        for f, syms in list((cm.symbols or {}).items())[:3]:
            for sym in syms[:3]:
                if len(sym["name"]) >= 3:
                    anchors.append(sym["name"].lower())
    return list(dict.fromkeys(anchors))[:8]


def create_interview_plan(ctx: PlanContext) -> List[QuestionPlan]:
    """Create up to 10-question interview plan covering all 4 areas and prioritizing anomalies."""
    plans: List[QuestionPlan] = []
    qid = 0
    top_project = ctx.projects[0] if ctx.projects else None
    other_projects = ctx.projects[1:] if len(ctx.projects) > 1 else []

    if top_project:
        plans.append(make_t1_question(qid, top_project, ctx)); qid += 1
        plans.append(make_t2_question(qid, top_project, ctx)); qid += 1
        plans.append(make_t5_question(qid, top_project, ctx)); qid += 1
        plans.append(make_t3_question(qid, top_project, ctx)); qid += 1

    if top_project and ctx.jd.must_have:
        plans.append(make_t6_question(qid, top_project, ctx.jd.must_have[0], ctx)); qid += 1

    if other_projects:
        plans.append(make_t1_question(qid, other_projects[0], ctx)); qid += 1
        plans.append(make_t5_question(qid, other_projects[0], ctx)); qid += 1
    elif top_project:
        plans.append(make_t5_question(qid, top_project, ctx, follow_up=True)); qid += 1

    if top_project:
        plans.append(make_t4_question(qid, top_project, ctx)); qid += 1

    if ctx.jd.must_have and len(ctx.jd.must_have) > 1:
        target = other_projects[0] if other_projects else top_project
        if target:
            plans.append(make_t6_question(qid, target, ctx.jd.must_have[1], ctx)); qid += 1
    elif ctx.jd.nice_to_have:
        target = other_projects[0] if other_projects else top_project
        if target:
            plans.append(make_t6_question(qid, target, ctx.jd.nice_to_have[0], ctx)); qid += 1

    if top_project and len(plans) < 10:
        build_info = ctx.build_infos.get(top_project.get("repo", ""))
        if build_info and getattr(build_info, 'status', '') == "success" and getattr(build_info, 'run_output', None):
            plans.append(make_t7_question(qid, top_project, ctx))
        else:
            plans.append(make_t2_question(qid, top_project, ctx, follow_up=True))

    plans = plans[:10]
    for plan in plans:
        if not plan.jd_requirement_ids:
            plan.jd_requirement_ids = assign_jd_requirements(plan, ctx.jd)
    return plans


def make_t1_question(qid: int, project: Dict, ctx: PlanContext) -> QuestionPlan:
    repo = project.get("repo")
    evidence: List[Evidence] = []
    if repo and repo in ctx.code_maps:
        cm = ctx.code_maps[repo]
        gf = ctx.git_facts_map[repo]
        src = _pick_source_file(cm)
        if src:
            ev = _safe_code_ev(repo, cm, src, 1, 30)
            if ev:
                evidence.append(ev)
        cev = _safe_commit_ev(repo, gf)
        if cev:
            evidence.append(cev)

    repo_anchors = _project_repo_anchors(project, ctx)
    return QuestionPlan(
        area=Area.UNDERSTANDING,
        focus="Project purpose and entrypoint",
        project=project["name"],
        target_level=1,
        jd_requirement_ids=[],
        template_id="T1_what",
        answer_key=[
            AnswerKeyFact(
                fact_id=f"q{qid}_purpose",
                text="Candidate describes the project's main purpose/function",
                evidence=evidence,
                anchors=["purpose", "function", "does", "project", project["name"].lower()] + repo_anchors[:3],
            ),
            AnswerKeyFact(
                fact_id=f"q{qid}_entrypoint",
                text="Candidate identifies main entrypoint or starting point",
                evidence=evidence,
                anchors=["main", "entry", "start", "run", "execute"] + repo_anchors[:3],
            ),
        ],
    )


def make_t2_question(qid: int, project: Dict, ctx: PlanContext, follow_up: bool = False) -> QuestionPlan:
    repo = project.get("repo")
    evidence: List[Evidence] = []
    focus = "core data flow"
    if repo and repo in ctx.code_maps:
        cm = ctx.code_maps[repo]
        src = _pick_source_file(cm)
        if src:
            ev = _safe_code_ev(repo, cm, src, 1, 40)
            if ev:
                evidence.append(ev)
            focus = src if not follow_up else "error handling and edge cases"
        if follow_up and cm.test_files:
            tev = _safe_code_ev(repo, cm, cm.test_files[0], 1, 30)
            if tev:
                evidence.append(tev)

    repo_anchors = _project_repo_anchors(project, ctx)
    return QuestionPlan(
        area=Area.UNDERSTANDING,
        focus=focus,
        project=project["name"],
        target_level=2,
        jd_requirement_ids=[],
        template_id="T2_how_alt" if follow_up else "T2_how",
        answer_key=[
            AnswerKeyFact(
                fact_id=f"q{qid}_flow",
                text="Candidate traces data/control flow through main components",
                evidence=evidence,
                anchors=["flow", "process", "handle", "call", "function", "method", "step"] + repo_anchors[:4],
            ),
            AnswerKeyFact(
                fact_id=f"q{qid}_components",
                text="Candidate names key modules/functions in the flow",
                evidence=evidence,
                anchors=["module", "function", "class", "component", "service"] + repo_anchors[:4],
            ),
        ],
    )


def make_t3_question(qid: int, project: Dict, ctx: PlanContext) -> QuestionPlan:
    repo = project.get("repo")
    evidence: List[Evidence] = []
    focus_subject = "its storage and architecture structure"

    if repo and repo in ctx.git_facts_map:
        gf = ctx.git_facts_map[repo]
        cm = ctx.code_maps.get(repo)
        for msg in gf.commit_messages:
            if msg["classification"] in ("instead_of", "refactor", "fix"):
                cev = _safe_commit_ev(repo, gf, msg["commit"])
                if cev:
                    evidence.append(cev)
                focus_subject = _clean_phrase(msg["subject"], 60)
                break
        if not evidence:
            cev = _safe_commit_ev(repo, gf)
            if cev:
                evidence.append(cev)
        src = _pick_source_file(cm)
        if src:
            ev = _safe_code_ev(repo, cm, src, 1, 35)
            if ev:
                evidence.append(ev)

    return QuestionPlan(
        area=Area.DESIGN_REASONING,
        focus=focus_subject,
        project=project["name"],
        target_level=3,
        jd_requirement_ids=[],
        template_id="T3_why",
        answer_key=[
            AnswerKeyFact(
                fact_id=f"q{qid}_tradeoff",
                text="Candidate explains a trade-off and the alternative considered",
                evidence=evidence,
                anchors=["tradeoff", "trade-off", "instead", "alternative", "chose", "decided", "because", "reason"],
            ),
            AnswerKeyFact(
                fact_id=f"q{qid}_history",
                text="Candidate references actual commit history or design evolution",
                evidence=evidence,
                anchors=["commit", "changed", "refactor", "rewrite", "switched", "replaced"] + extract_keywords(focus_subject)[:4],
            ),
        ],
    )


def make_t4_question(qid: int, project: Dict, ctx: PlanContext) -> QuestionPlan:
    repo = project.get("repo")
    evidence: List[Evidence] = []
    if repo and repo in ctx.code_maps:
        cm = ctx.code_maps[repo]
        for f in (getattr(cm, "file_paths", []) or [])[:2]:
            if not f.startswith('.'):
                ev = _safe_code_ev(repo, cm, f, 1, 40)
                if ev:
                    evidence.append(ev)

    constraints = [
        "10x larger input",
        "crash survival mid-write",
        "a second storage backend",
        "concurrent request handling",
        "50% memory reduction",
    ]
    focus = constraints[qid % len(constraints)]
    return QuestionPlan(
        area=Area.DESIGN_REASONING,
        focus=focus,
        project=project["name"],
        target_level=4,
        jd_requirement_ids=[],
        template_id="T4_adapt",
        answer_key=[
            AnswerKeyFact(
                fact_id=f"q{qid}_bottleneck",
                text="Candidate identifies current bottleneck or limitation",
                evidence=evidence,
                anchors=["bottleneck", "limit", "scale", "performance", "memory", "cpu", "io", "concurrent"],
            ),
            AnswerKeyFact(
                fact_id=f"q{qid}_changes",
                text="Candidate describes specific modules/files/data structures to change",
                evidence=evidence,
                anchors=["change", "modify", "refactor", "replace", "add", "new", "implement", "module", "class", "function"],
            ),
            AnswerKeyFact(
                fact_id=f"q{qid}_tradeoff",
                text="Candidate explains trade-offs of the proposed changes",
                evidence=evidence,
                anchors=["tradeoff", "trade-off", "cost", "benefit", "complexity", "consistency", "latency"],
            ),
        ],
    )


def make_t5_question(qid: int, project: Dict, ctx: PlanContext, follow_up: bool = False) -> QuestionPlan:
    repo = project.get("repo")
    evidence: List[Evidence] = []
    template_id = "T5_ownership_alt"
    focus = "the hardest part to build"
    extra_anchors: List[str] = []

    if repo and repo in ctx.git_facts_map:
        gf = ctx.git_facts_map[repo]
        cm = ctx.code_maps.get(repo)
        bi = ctx.build_infos.get(repo)

        # Priority 1: Failing build anomaly (e.g., emberkv missing core.hpp)
        if bi and getattr(bi, "status", "") == "failure" and not follow_up:
            err_line = next((l.strip() for l in (bi.build_log or "").split('\n') if "error" in l.lower()), "")
            evidence.append({"type": "build", "repo": repo, "quote": err_line[:120]} if err_line else {"type": "build", "repo": repo})
            cev = _safe_commit_ev(repo, gf)
            if cev:
                evidence.append(cev)
            focus = _clean_phrase(err_line or "the build error", 60)
            template_id = "T5_build_failure"
            extra_anchors.extend(extract_keywords(err_line)[:4])
        # Priority 2: Contradicted resume claims (e.g., missing Redis/JWT, multi-author overclaim, third-party LICENSE)
        elif any(c.get("status") == "contradicted" for c in project.get("claims", [])) and not follow_up:
            bad = next(c for c in project["claims"] if c.get("status") == "contradicted")
            evidence.extend(bad.get("evidence", [])[:2])
            focus = _clean_phrase(bad["claim"], 60)
            template_id = "T5_claim_probe"
            extra_anchors.extend(extract_keywords(bad["claim"])[:4])
        # Priority 3: Multi-author repository
        elif len(gf.authors) > 1:
            cev = _safe_commit_ev(repo, gf)
            if cev:
                evidence.append(cev)
            focus = "your own modules versus your teammates' modules"
            template_id = "T5_multiauthor"
        else:
            anchor_commits = [m for m in gf.commit_messages if m["classification"] in ("fix", "feature", "instead_of")]
            if anchor_commits:
                cev = _safe_commit_ev(repo, gf, anchor_commits[0]["commit"])
                if cev:
                    evidence.append(cev)
                if follow_up:
                    focus = _clean_phrase(anchor_commits[0]["subject"], 50)
                    template_id = "T5_ownership"
                else:
                    focus = "initial implementation"
                    template_id = "T5_ownership_first"
            else:
                cev = _safe_commit_ev(repo, gf)
                if cev:
                    evidence.append(cev)

        if not any(e.get("type") == "code" for e in evidence) and cm:
            src = _pick_source_file(cm)
            if src:
                ev = _safe_code_ev(repo, cm, src, 1, 30)
                if ev:
                    evidence.append(ev)

        # Add early-commit & core module keywords so non-native technical answers match naturally
        for m in gf.commit_messages[-3:]:
            extra_anchors.extend(extract_keywords(m.get("subject", ""))[:3])
        if cm:
            for f in (getattr(cm, "file_paths", []) or [])[:8]:
                stem = f.split('/')[-1].split('.')[0].lower()
                if len(stem) >= 3:
                    extra_anchors.append(stem)

    extra_anchors = list(dict.fromkeys(extra_anchors))[:10]
    return QuestionPlan(
        area=Area.OWNERSHIP,
        focus=focus,
        project=project["name"],
        target_level=2,
        jd_requirement_ids=[],
        template_id=template_id,
        answer_key=[
            AnswerKeyFact(
                fact_id=f"q{qid}_personal",
                text="Candidate gives specific account of what they wrote, fixed, or debugged",
                evidence=evidence,
                anchors=["i ", "my ", "me ", "we ", "built", "wrote", "implemented", "fixed", "debugged", "spent"] + extra_anchors,
            ),
            AnswerKeyFact(
                fact_id=f"q{qid}_specifics",
                text="Candidate cites real files, functions, or commit history details",
                evidence=evidence,
                anchors=["commit", "change", "line", "function", "file", "module", "bug", "issue"] + extra_anchors,
            ),
        ],
    )


def make_t6_question(qid: int, project: Dict, requirement: str, ctx: PlanContext) -> QuestionPlan:
    repo = project.get("repo")
    evidence: List[Evidence] = [{"type": "job_description", "quote": requirement}]
    req_idx = next((i for i, r in enumerate(ctx.jd.requirements) if r == requirement), None)
    req_ids = [f"R{req_idx + 1:03d}"] if req_idx is not None else []

    if repo and repo in ctx.retrieval_indices:
        results = ctx.retrieval_indices[repo].search(requirement, top_k=2, exclude_docs=True)
        cm = ctx.code_maps.get(repo)
        for r in results:
            ev = _safe_code_ev(repo, cm, r["file"], r["start_line"], r["end_line"])
            if ev:
                evidence.append(ev)

    req_short = cap_focus(requirement, 80)
    return QuestionPlan(
        area=Area.JOB_FIT,
        focus=req_short,
        project=project["name"],
        target_level=2,
        jd_requirement_ids=req_ids,
        template_id="T6_job_fit",
        answer_key=[
            AnswerKeyFact(
                fact_id=f"q{qid}_implements",
                text="Candidate explains how project implements or relates to this requirement",
                evidence=evidence,
                anchors=extract_keywords(requirement),
            ),
            AnswerKeyFact(
                fact_id=f"q{qid}_evidence",
                text="Candidate points to specific code or design that addresses the requirement",
                evidence=evidence,
                anchors=["code", "implement", "handle", "support", "feature", "module", "class", "function"],
            ),
        ],
    )


def make_t7_question(qid: int, project: Dict, ctx: PlanContext) -> QuestionPlan:
    repo = project.get("repo")
    evidence: List[Evidence] = []
    if repo and repo in ctx.build_infos:
        bi = ctx.build_infos[repo]
        if getattr(bi, 'run_output', None):
            lines = [l.strip() for l in bi.run_output.strip().split('\n') if l.strip()]
            if lines:
                evidence.append({"type": "build", "repo": repo, "quote": lines[0][:120]})

    return QuestionPlan(
        area=Area.UNDERSTANDING,
        focus="Program output from build",
        project=project["name"],
        target_level=1,
        jd_requirement_ids=[],
        template_id="T7_run_output",
        answer_key=[
            AnswerKeyFact(
                fact_id=f"q{qid}_output",
                text="Candidate correctly describes program output",
                evidence=evidence,
                anchors=["print", "output", "log", "console", "stdout", "result", "test", "pass"],
            ),
        ],
    )


def assign_jd_requirements(plan: QuestionPlan, jd: ParsedJD) -> List[str]:
    req_ids = []
    focus_words = set(extract_keywords(plan.focus.lower()))
    for i, req in enumerate(jd.requirements):
        req_words = set(extract_keywords(req))
        if req_words & focus_words:
            req_ids.append(f"R{i+1:03d}")
    return req_ids


def build_custom_question_plan(
    question: str,
    turn: int,
    projects: List[Dict],
    jd_requirements: List[str],
    code_maps: Dict[str, CodeMap],
    retrieval_indices: Dict[str, RetrievalIndex],
    git_facts_map: Dict[str, GitFacts],
    default_project: str = "",
    build_infos: Optional[Dict[str, any]] = None,
) -> QuestionPlan:
    """Dynamically construct a QuestionPlan + code-grounded AnswerKeyFacts for an interviewer's custom question."""
    q_lower = question.lower()

    # 1. Detect project
    chosen_project = default_project or (projects[0]["name"] if projects else "")
    for p in projects:
        pname = p["name"].lower()
        rname = (p.get("repo") or "").lower()
        if pname in q_lower or (rname and rname in q_lower):
            chosen_project = p["name"]
            break

    repo_name = next((p.get("repo") for p in projects if p["name"] == chosen_project), None)

    # 2. Infer area and target level from question phrasing
    if any(kw in q_lower for kw in [
        "you write", "did you", "your commit", "your part", "teammate", "author", "longest",
        "bug you fixed", "built first", "fail to compile", "build fail", "compile fail", "missing",
    ]):
        area = Area.OWNERSHIP
        target_level = 2
    elif any(kw in q_lower for kw in ["if ", "10x", "ten times", "new constraint", "would break", "crash", "scale", "adapt", "extend", "concurrent"]):
        area = Area.DESIGN_REASONING
        target_level = 4
    elif any(kw in q_lower for kw in ["why ", "trade-off", "tradeoff", "instead of", "alternative", "chose", "decision"]):
        area = Area.DESIGN_REASONING
        target_level = 3
    elif any(kw in q_lower for kw in ["requirement", "job", "sql", "rest", "docker", "testing", "redis", "jwt"]):
        area = Area.JOB_FIT
        target_level = 2
    elif any(kw in q_lower for kw in ["how does", "walk me through", "step by step", "flow", "work internally", "implement"]):
        area = Area.UNDERSTANDING
        target_level = 2
    else:
        area = Area.UNDERSTANDING
        target_level = 1

    # 3. Retrieve relevant code evidence from the target repo
    evidence: List[Evidence] = []
    anchors = extract_keywords(question)
    # Include any filenames explicitly mentioned in the question or build_log (e.g. core.hpp)
    anchors.extend(re.findall(r'\b[\w/-]+\.\w+\b', question.lower()))
    if build_infos and repo_name and repo_name in build_infos:
        bi = build_infos[repo_name]
        if getattr(bi, 'status', '') == 'failure' and getattr(bi, 'build_log', ''):
            anchors.extend(re.findall(r'\b[\w/-]+\.\w+\b', bi.build_log.lower()))
            err_line = next((l.strip() for l in bi.build_log.split('\n') if 'error' in l.lower()), '')
            evidence.append({"type": "build", "repo": repo_name, "quote": err_line[:120]} if err_line else {"type": "build", "repo": repo_name})
    anchors = list(dict.fromkeys(anchors))
    if repo_name and repo_name in retrieval_indices:
        ri = retrieval_indices[repo_name]
        cm = code_maps.get(repo_name)
        hits = ri.search(question, top_k=3, exclude_docs=True)
        for h in hits:
            ev = _safe_code_ev(repo_name, cm, h["file"], h["start_line"], h["end_line"])
            if ev:
                evidence.append(ev)
        if not evidence and cm:
            src = _pick_source_file(cm)
            if src:
                ev = _safe_code_ev(repo_name, cm, src, 1, 30)
                if ev:
                    evidence.append(ev)
        if repo_name in git_facts_map:
            cev = _safe_commit_ev(repo_name, git_facts_map[repo_name])
            if cev:
                evidence.append(cev)

    # 4. Match JD requirement IDs
    q_words = set(anchors)
    jd_req_ids = []
    for i, req in enumerate(jd_requirements):
        req_words = set(extract_keywords(req))
        if len(q_words & req_words) >= 2 or (area == Area.JOB_FIT and (q_words & req_words)):
            jd_req_ids.append(f"R{i+1:03d}")

    return QuestionPlan(
        area=area,
        focus=cap_focus(question, 80),
        project=chosen_project,
        target_level=target_level,
        jd_requirement_ids=jd_req_ids,
        template_id="custom",
        answer_key=[
            AnswerKeyFact(
                fact_id=f"custom_t{turn}_main",
                text=f"Candidate directly answers: {cap_focus(question, 70)}",
                evidence=evidence,
                anchors=anchors[:8] if anchors else ["project", "code", "implement"],
            )
        ],
    )
