"""InterviewerSystem: Main class implementing the 7 harness methods."""

from __future__ import annotations
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Any, Optional
from interviewer.types import (
    Brief, Suggestion, Assessment, Notes, Report, Ranking,
    InterviewMode, Area, TurnRecord, AnswerKeyFact, QuestionPlan, Evidence,
)
from interviewer.evidence import (
    make_code_evidence, make_commit_evidence,
    validate_brief, validate_report,
)
from interviewer.resume import parse_resume, match_projects_to_repos
from interviewer.jd import parse_job_description
from interviewer.repo import (
    extract_git_facts, build_code_map, build_retrieval_index,
    parse_build_info, BuildInfo, GitFacts, CodeMap, RetrievalIndex,
)
from interviewer.verify import verify_claim, rank_projects_by_relevance
from interviewer.plan import (
    create_interview_plan, PlanContext, build_custom_question_plan,
    cap_focus, cap_question,
)
from interviewer.questions import instantiate_question
from interviewer.judge import grade_answer
from interviewer.notes import NotesStore
from interviewer.verdict import (
    compute_skill_level, compute_project_verdict, compute_overall_verdict,
    compute_job_fit, generate_summary, assemble_report, HeuristicsRegistry,
)
from interviewer.rank import rank_candidates
from interviewer.trust import sanitize_injection, extract_github_handle
from interviewer.metrics import get_metrics


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class InterviewerSystem:
    """Main interviewer system implementing the 7 harness methods."""

    def __init__(self):
        self.mode: Optional[InterviewMode] = None
        self.projects: List[Dict] = []
        self.plan: List[QuestionPlan] = []
        self._plan_cursor: int = 0
        self.turn_records: List[TurnRecord] = []
        self.notes_store = NotesStore()
        self.heuristics = HeuristicsRegistry()

        # Repo data
        self.git_facts_map: Dict[str, GitFacts] = {}
        self.code_maps: Dict[str, CodeMap] = {}
        self.retrieval_indices: Dict[str, RetrievalIndex] = {}
        self.build_infos: Dict[str, BuildInfo] = {}
        self.build_results: List[Dict] = []

        # JD data
        self.jd_requirements: List[str] = []
        self.jd_must_have: List[str] = []
        self.jd_nice_to_have: List[str] = []

        # State
        self.current_turn = 0
        self.current_question = ""
        self.current_suggested_question = ""
        self.current_area = ""
        self.current_project = ""
        self.active_plan_item: Optional[QuestionPlan] = None
        self.current_is_clarification = False

        self.candidate_name = ""
        self.candidate_email = ""
        self.candidate_handles: List[str] = []
        self.identity_resolved: Dict[str, bool] = {}

        # Adaptive follow-up / clarification tracking
        self.pending_clarification: Optional[str] = None
        self.pending_clarification_project: str = ""
        self.pending_clarification_area: str = ""
        self.pending_clarification_evidence: List[Evidence] = []
        self.pending_clarification_key: List[AnswerKeyFact] = []
        self._followed_up_topics: set = set()

        self.temp_dir: Optional[str] = None

    def start(
        self,
        resume: Dict[str, str],
        repos: List[Dict[str, str]],
        job_description: Dict[str, str],
        build_results: List[Dict[str, Any]],
        mode: str,
    ) -> Brief:
        """Initialize interview with candidate data."""
        metrics = get_metrics()
        with metrics.time_method("start"):
            self.mode = InterviewMode(mode)
            self.build_results = build_results

            # Pre-warm LLM runtime during start() (10 min budget) so suggest/record stay <20s
            if os.environ.get("INTERVIEWER_DISABLE_LLM", "0") != "1":
                try:
                    from interviewer.llm.runtime import get_llm_runtime
                    get_llm_runtime()
                except Exception:
                    pass

            resume_text = self._read_file(resume["text_path"])
            parsed_resume = parse_resume(resume_text)
            self.candidate_name = self._extract_name(resume_text)
            self.candidate_email = self._extract_email(resume_text)

            handles = set()
            for r in repos:
                h = extract_github_handle(r.get("url", ""))
                if h:
                    handles.add(h)
            rh = extract_github_handle(resume_text)
            if rh:
                handles.add(rh)
            self.candidate_handles = sorted(handles)

            jd_text = self._read_file(job_description["path"])
            parsed_jd = parse_job_description(jd_text)
            self.jd_requirements = parsed_jd.requirements
            self.jd_must_have = parsed_jd.must_have
            self.jd_nice_to_have = parsed_jd.nice_to_have

            repo_paths = self._prepare_repos(repos)
            project_repo_map = match_projects_to_repos(parsed_resume.projects, repos)

            for repo in repos:
                repo_name = repo["name"]
                repo_path = repo_paths.get(repo_name)
                if repo_path:
                    self._analyze_repo(repo_name, repo_path)

            self.projects = []
            for project in parsed_resume.projects:
                repo_name = project_repo_map.get(project["name"])
                build_status = "unknown"
                if repo_name:
                    br = next((b for b in build_results if b["repo"] == repo_name), None)
                    if br:
                        build_status = br["status"]

                claims = []
                for claim_text in project.get("claims", []):
                    result = verify_claim(
                        claim=claim_text,
                        project_name=project["name"],
                        repo_name=repo_name,
                        git_facts=self.git_facts_map.get(repo_name) if repo_name else None,
                        code_map=self.code_maps.get(repo_name) if repo_name else None,
                        retrieval_index=self.retrieval_indices.get(repo_name) if repo_name else None,
                        build_info=self.build_infos.get(repo_name) if repo_name else None,
                        candidate_name=self.candidate_name,
                        candidate_email=self.candidate_email,
                        handles=self.candidate_handles,
                    )
                    claims.append({
                        "claim": claim_text,
                        "status": result.status,
                        "evidence": result.evidence,
                    })

                    if "test" in claim_text.lower() and re.search(r'\d+\s*(?:unit|automated|integration)?\s*tests?', claim_text.lower()):
                        self.heuristics.record(
                            "H5_test_count_tolerance",
                            result.status.value,
                            0.20,
                            result.details or result.status.value,
                        )

                    gf = self.git_facts_map.get(repo_name) if repo_name else None
                    head_commit = gf.head_commit if gf else ""
                    self.notes_store.update_from_claim_verification(
                        project["name"],
                        claim_text,
                        result.status.value,
                        result.evidence,
                        resume_text,
                        repo_name or "",
                        head_commit,
                    )

                statements = self._build_statements(project, repo_name, claims)
                self.projects.append({
                    "name": project["name"],
                    "repo": repo_name,
                    "overview": self._generate_overview(project, repo_name, build_status),
                    "relevance": self._generate_relevance(project, repo_name),
                    "build_status": build_status,
                    "claims": claims,
                    "statements": statements,
                })

            self.projects = rank_projects_by_relevance(
                self.projects,
                self.jd_requirements,
                self.git_facts_map,
                self.code_maps,
                self.retrieval_indices,
            )

            ctx = PlanContext(
                projects=self.projects,
                jd=parsed_jd,
                git_facts_map=self.git_facts_map,
                code_maps=self.code_maps,
                retrieval_indices=self.retrieval_indices,
                build_infos=self.build_infos,
                identity_resolved=self.identity_resolved,
                candidate_name=self.candidate_name,
            )
            self.plan = create_interview_plan(ctx)
            self._plan_cursor = 0

            # Record repository heuristics
            for project in self.projects:
                repo_name = project.get("repo")
                if repo_name and repo_name in self.git_facts_map:
                    gf = self.git_facts_map[repo_name]
                    self.heuristics.record(
                        "H1_bulk_history",
                        round(gf.largest_commit_share, 4),
                        0.80,
                        "bulk_history" if gf.largest_commit_share >= 0.80 and gf.commit_count <= 3 else "normal",
                    )
                    if len(gf.authors) > 1:
                        share = self._compute_authorship_share(gf)
                        self.heuristics.record(
                            "H2_authorship_share",
                            round(share, 4),
                            0.30,
                            "low_share" if share < 0.30 else "sufficient_share",
                        )
                    if self.candidate_name and repo_name in self.identity_resolved:
                        resolved = self.identity_resolved[repo_name]
                        self.heuristics.record(
                            "H3_identity_resolution",
                            1.0 if resolved else 0.0,
                            0.5,
                            "resolved" if resolved else "unresolved",
                        )
                        details = "resolved via git author matching" if resolved else "could not match to git authors"
                        self.notes_store.update_identity(
                            project["name"], resolved, details, "", repo_name, gf.head_commit
                        )
                    if gf.injection_findings:
                        self.heuristics.record("H9_injection", len(gf.injection_findings), 1, "repo_injection_ignored")
                        self.notes_store.update_repo_injection(repo_name, gf.injection_findings)

            brief = self._generate_brief()
            errors = validate_brief(brief)
            if errors:
                _log(f"WARNING: Brief validation errors: {errors}")
            return brief

    def _prepare_repos(self, repos: List[Dict]) -> Dict[str, str]:
        if self.temp_dir is None:
            self.temp_dir = tempfile.mkdtemp(prefix="interviewer_repos_")
        repo_paths = {}
        for repo in repos:
            bundle_path = repo.get("path") or repo.get("bundle")
            if bundle_path and os.path.exists(bundle_path):
                clone_path = os.path.join(self.temp_dir, repo["name"])
                subprocess.run(["git", "clone", bundle_path, clone_path], capture_output=True, check=True)
                subprocess.run(["git", "-C", clone_path, "checkout", "main"], capture_output=True)
                repo_paths[repo["name"]] = clone_path
        return repo_paths

    def _analyze_repo(self, repo_name: str, repo_path: str):
        gf = extract_git_facts(repo_path, repo_name, self.candidate_name, self.candidate_email, self.candidate_handles)
        self.git_facts_map[repo_name] = gf
        self.identity_resolved[repo_name] = self._resolve_identity(gf)

        cm = build_code_map(repo_path, repo_name)
        self.code_maps[repo_name] = cm

        ri = build_retrieval_index(cm)
        self.retrieval_indices[repo_name] = ri

        build_result = next((b for b in self.build_results if b["repo"] == repo_name), None)
        if build_result:
            self.build_infos[repo_name] = parse_build_info(build_result)

    def _resolve_identity(self, gf: GitFacts) -> bool:
        if not self.candidate_name and not self.candidate_handles:
            return False
        for info in gf.authors.values():
            an = info["name"].lower().strip()
            ae = info["email"].lower().strip()
            if self.candidate_email and ae == self.candidate_email.lower().strip():
                return True
            if self.candidate_name:
                c_toks = set(self.candidate_name.lower().split())
                a_toks = set(an.split())
                if c_toks and len(c_toks & a_toks) / len(c_toks) >= 0.5:
                    return True
            for h in self.candidate_handles:
                if h.lower() in an or h.lower() in ae:
                    return True
        return False

    def _compute_authorship_share(self, gf: Optional[GitFacts]) -> float:
        if not gf or not gf.authors:
            return 0.0
        total = sum(a["commits"] for a in gf.authors.values())
        if total <= 0:
            return 0.0
        for info in gf.authors.values():
            an = info["name"].lower().strip()
            ae = info["email"].lower().strip()
            if (self.candidate_email and ae == self.candidate_email.lower().strip()) or (
                self.candidate_name and set(self.candidate_name.lower().split()) & set(an.split())
            ) or any(h.lower() in an or h.lower() in ae for h in self.candidate_handles):
                return info["commits"] / total
        return 0.0

    def _read_file(self, path: str) -> str:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            return f.read()

    def _extract_name(self, resume_text: str) -> str:
        for line in resume_text.split('\n'):
            line = line.strip()
            if line and not line.startswith(('-', '*', '\u2022', '#', 'http')):
                parts = line.split()
                if 2 <= len(parts) <= 3 and all(p[0].isupper() for p in parts if p):
                    return line
        return ""

    def _extract_email(self, resume_text: str) -> str:
        match = re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', resume_text)
        return match.group(0) if match else ""

    def _generate_overview(self, project: Dict, repo_name: Optional[str], build_status: str) -> str:
        if not repo_name or repo_name not in self.git_facts_map:
            return f"{project['name']}: No repository linked."
        gf = self.git_facts_map[repo_name]
        cm = self.code_maps.get(repo_name)
        paths = getattr(cm, "file_paths", []) if cm else []
        exts = sorted({f.split('.')[-1] for f in paths if '.' in f and not f.startswith('.')})
        lang = ", ".join(exts) if exts else "unknown"
        eps = ", ".join(gf.entrypoints[:3]) if gf.entrypoints else "none"
        overview = f"{project['name']}: {gf.commit_count} commits, {len(paths)} files ({lang}). Main entrypoints: {eps}."
        if build_status == "failure":
            overview += " Build failed."
        return overview

    def _generate_relevance(self, project: Dict, repo_name: Optional[str]) -> str:
        if not repo_name:
            return "No repository to assess relevance."
        project_claims = " ".join(project.get("claims", [])).lower()
        matches = sum(1 for req in self.jd_requirements if any(w in project_claims for w in req.lower().split()[:5]))
        if matches >= 3:
            return f"High relevance: matches {matches} job requirements."
        if matches >= 1:
            return f"Moderate relevance: matches {matches} job requirements."
        return "Low relevance: minimal keyword overlap with job requirements."

    def _build_statements(self, project: Dict, repo_name: Optional[str], claims: List[Dict]) -> List[Dict]:
        statements = []
        if repo_name and repo_name in self.git_facts_map:
            gf = self.git_facts_map[repo_name]
            head_commit = gf.head_commit if len(gf.head_commit) >= 7 else None
            ev = [make_commit_evidence(repo_name, head_commit)] if head_commit else []
            if ev:
                statements.append({"text": f"Repository has {gf.commit_count} commits on main.", "evidence": ev})
                statements.append({"text": f"Repository has {len(gf.authors)} author(s).", "evidence": ev})
                if gf.test_counts.get("test_functions", 0) > 0:
                    statements.append({
                        "text": f"Repository has {gf.test_counts['test_functions']} test functions in {gf.test_counts['test_files']} test files.",
                        "evidence": ev,
                    })
            bi = self.build_infos.get(repo_name)
            if bi and bi.status == "failure":
                err_line = next((l.strip() for l in (bi.build_log or "").split('\n') if "error" in l.lower()), "")
                bev = {"type": "build", "repo": repo_name}
                if err_line:
                    bev["quote"] = err_line[:120]
                statements.append({"text": f"Build failed (exit code {bi.exit_codes.get('build', 'unknown')}).", "evidence": [bev]})

        for claim in claims:
            if claim["status"] in ("verified", "contradicted") and claim["evidence"]:
                prefix = "Verified" if claim["status"] == "verified" else "Contradicted"
                statements.append({"text": f"{prefix}: {claim['claim']}", "evidence": claim["evidence"]})

        return statements

    def _generate_brief(self) -> Brief:
        summary = f"Candidate {self.candidate_name or 'Unknown'} claims {len(self.projects)} project(s). "
        summary += f"Interview mode: {self.mode.value}. "
        repo_count = sum(1 for p in self.projects if p["repo"])
        summary += f"{repo_count} project(s) have linked repositories. "
        if self.identity_resolved:
            resolved_count = sum(1 for v in self.identity_resolved.values() if v)
            summary += f"Identity resolved for {resolved_count}/{len(self.identity_resolved)} repo(s). "

        plan_summary = []
        for plan_item in self.plan:
            area_str = plan_item.area.value if hasattr(plan_item.area, 'value') else str(plan_item.area)
            plan_summary.append(f"{area_str}: {cap_focus(plan_item.focus, 50)}")
        summary += "Plan: " + "; ".join(plan_summary[:5]) + ("..." if len(plan_summary) > 5 else "")

        return {
            "summary": summary,
            "projects": self.projects,
            "plan": [
                {
                    "area": p.area.value if hasattr(p.area, 'value') else str(p.area),
                    "focus": p.focus,
                }
                for p in self.plan
            ],
        }

    def suggest(self) -> Suggestion:
        """Suggest next single-line code-grounded question (or null to end in ai_only)."""
        metrics = get_metrics()
        with metrics.time_method("suggest"):
            self.current_turn = len(self.turn_records) + 1
            if self.current_turn > 10:
                return {"question": None, "reason": "Question limit of 10 reached."}

            if self.mode == InterviewMode.AI_ONLY and self._should_stop_ai_only():
                return {"question": None, "reason": "Sufficient evidence gathered or interview failed to make progress."}

            # 1. Pending clarification after contradiction (does not consume/skip plan items)
            if self.pending_clarification:
                q = cap_question(self.pending_clarification.replace("\n", " "))
                area = self.pending_clarification_area or self.current_area or "ownership"
                proj = self.pending_clarification_project or self.current_project
                ev = list(self.pending_clarification_evidence)
                self.current_suggested_question = q
                self.current_area = area
                self.current_project = proj
                self.current_is_clarification = True
                self.active_plan_item = QuestionPlan(
                    area=Area(area),
                    focus="Clarification after contradiction",
                    project=proj,
                    target_level=2,
                    jd_requirement_ids=[],
                    template_id="clarification",
                    answer_key=self.pending_clarification_key,
                )
                self.pending_clarification = None
                return {
                    "question": q,
                    "reason": "Clarification requested after code-contradicted claim.",
                    "area": area,
                    "project": proj,
                    "evidence": ev,
                }

            # 2. Advance through remaining plan items, skipping items already covered by interviewer's custom questions
            while self._plan_cursor < len(self.plan):
                plan_item = self.plan[self._plan_cursor]
                self._plan_cursor += 1
                area_str = plan_item.area.value if hasattr(plan_item.area, 'value') else str(plan_item.area)
                if self._already_covered_by_custom(plan_item.project, area_str, plan_item.target_level):
                    continue
                question, answer_key = instantiate_question(plan_item)
                plan_item.answer_key = answer_key
                self.current_suggested_question = question.replace("\n", " ")
                self.current_area = area_str
                self.current_project = plan_item.project
                self.current_is_clarification = False
                self.active_plan_item = plan_item

                ev: List[Evidence] = []
                seen = set()
                for f in answer_key:
                    for e in f.evidence:
                        k = (e.get("type"), e.get("repo"), e.get("path"), e.get("start_line"), e.get("commit"))
                        if k not in seen:
                            seen.add(k)
                            ev.append(e)

                return {
                    "question": self.current_suggested_question,
                    "reason": cap_focus(plan_item.focus, 140).replace("\n", " "),
                    "area": area_str,
                    "project": plan_item.project,
                    "evidence": ev[:4],
                }

            return {"question": None, "reason": "All planned interview areas covered."}

    def _already_covered_by_custom(self, project: str, area: str, target_level: int) -> bool:
        for t in self.turn_records:
            t_area = t.area.value if hasattr(t.area, 'value') else str(t.area)
            if t.project == project and t_area == area and getattr(t, 'target_level', 1) >= target_level and t.coverage_ratio >= 0.6:
                return True
        return False

    def _should_stop_ai_only(self) -> bool:
        # Don't stop on turn 1 or before at least 4 turns unless 2 consecutive empty/failed ownership turns
        areas_covered = {
            (t.area.value if hasattr(t.area, 'value') else str(t.area))
            for t in self.turn_records
            if t.coverage_ratio >= 0.6 and t.grounded_tokens >= 1
        }
        if len(areas_covered) >= 4 and len(self.turn_records) >= 5:
            return True
        if len(self.turn_records) >= 3:
            last_two = self.turn_records[-2:]
            if all(t.coverage_ratio < 0.3 and t.grounded_tokens == 0 and not t.contradictions for t in last_two):
                # Also stop if we've had 3+ totally empty/ungrounded turns with no progress
                if sum(1 for t in self.turn_records if t.coverage_ratio == 0 and t.grounded_tokens == 0) >= 3:
                    return True
        return False

    def asked(self, question: str) -> Dict:
        """Record the question actually asked (adapting if interviewer asked their own)."""
        self.current_question = question
        norm_asked = " ".join(question.strip().lower().split())
        norm_sug = " ".join((self.current_suggested_question or "").strip().lower().split())

        if norm_asked and norm_asked != norm_sug and not self.current_is_clarification:
            # Interviewer modified or asked their own question! Build custom code-grounded answer key.
            self.active_plan_item = build_custom_question_plan(
                question=question,
                turn=self.current_turn,
                projects=self.projects,
                jd_requirements=self.jd_requirements,
                code_maps=self.code_maps,
                retrieval_indices=self.retrieval_indices,
                git_facts_map=self.git_facts_map,
                default_project=self.current_project,
                build_infos=self.build_infos,
            )
            self.current_area = self.active_plan_item.area.value if hasattr(self.active_plan_item.area, 'value') else str(self.active_plan_item.area)
            self.current_project = self.active_plan_item.project
        return {}

    def record(self, candidate_answer: str) -> Assessment:
        """Grade the candidate's answer against the question actually asked."""
        metrics = get_metrics()
        with metrics.time_method("record"):
            turn = self.current_turn
            plan_item = self.active_plan_item
            answer_key = list(plan_item.answer_key) if (plan_item and plan_item.answer_key) else []

            repo_name = next((p.get("repo") for p in self.projects if p["name"] == self.current_project), None)
            retrieval_index = self.retrieval_indices.get(repo_name) if repo_name else None

            _, inj_hits = sanitize_injection(candidate_answer)
            if inj_hits:
                self.heuristics.record("H9_injection", len(inj_hits), 1, "answer_injection_ignored")
                self.notes_store.update_injection(turn, inj_hits)

            grade = grade_answer(
                turn=turn,
                question=self.current_question,
                answer=candidate_answer,
                answer_key=answer_key,
                retrieval_index=retrieval_index,
                use_llm=True,
            )

            turn_record = TurnRecord(
                turn=turn,
                question=self.current_question,
                answer=candidate_answer,
                suggested_question=self.current_suggested_question,
                area=self.current_area,
                project=self.current_project,
                judgments=grade.judgments,
                coverage_ratio=grade.coverage_ratio,
                contradictions=grade.contradictions,
                grounded_tokens=grade.grounded_tokens,
                follow_up=grade.follow_up,
                assessment=grade.assessment,
                evidence=grade.evidence,
                jd_requirement_ids=list(plan_item.jd_requirement_ids) if plan_item else [],
                target_level=plan_item.target_level if plan_item else 1,
                is_clarification=self.current_is_clarification,
            )
            self.turn_records.append(turn_record)
            self.notes_store.update_from_turn(turn_record, self.current_project)

            self.heuristics.record(
                "H6_coverage_pass",
                round(grade.coverage_ratio, 4),
                0.60,
                "pass" if grade.coverage_ratio >= 0.60 else ("partial" if grade.coverage_ratio >= 0.30 else "fail"),
            )
            self.heuristics.record(
                "H8_vagueness",
                grade.grounded_tokens,
                0,
                "vague" if grade.grounded_tokens == 0 else "grounded",
            )

            # Set pending clarification after first code-anchored contradiction
            has_code_contradiction = any(j.label == "contradicted" and j.code_evidence for j in grade.judgments)
            if has_code_contradiction and grade.follow_up and not self.current_is_clarification:
                topic_key = ("clarify", self.current_project, tuple(grade.contradictions))
                if topic_key not in self._followed_up_topics:
                    self._followed_up_topics.add(topic_key)
                    self.pending_clarification = grade.follow_up
                    self.pending_clarification_project = self.current_project
                    self.pending_clarification_area = self.current_area
                    ev = [e for j in grade.judgments for e in j.code_evidence]
                    self.pending_clarification_evidence = ev[:3]
                    self.pending_clarification_key = answer_key

            return {
                "assessment": grade.assessment,
                "follow_up": grade.follow_up,
                "evidence": grade.evidence,
            }

    def notes(self) -> Notes:
        metrics = get_metrics()
        with metrics.time_method("notes"):
            return self.notes_store.get_notes()

    def report(self) -> Report:
        metrics = get_metrics()
        with metrics.time_method("report"):
            project_verdicts = []
            for project in self.projects:
                repo_name = project.get("repo")
                gf = self.git_facts_map.get(repo_name) if repo_name else None
                share = self._compute_authorship_share(gf)
                pv = compute_project_verdict(
                    project_name=project["name"],
                    repo_name=repo_name,
                    turn_records=self.turn_records,
                    notes=self.notes_store,
                    git_facts=gf,
                    identity_resolved=self.identity_resolved.get(repo_name, False) if repo_name else False,
                    authorship_share=share,
                    claims=project.get("claims", []),
                )
                project_verdicts.append(pv)

            overall_verdict, verdict_evidence = compute_overall_verdict(project_verdicts, self.projects)

            skills = {}
            for area in ("ownership", "understanding", "design_reasoning"):
                skills[area] = compute_skill_level(Area(area), self.turn_records, None, self.notes_store)

            job_fit = compute_job_fit(self.jd_requirements, self.turn_records, project_verdicts)
            summary = generate_summary(overall_verdict, project_verdicts, skills, job_fit, self.turn_records)

            report = assemble_report(
                overall_verdict=overall_verdict,
                verdict_evidence=verdict_evidence,
                summary=summary,
                project_verdicts=project_verdicts,
                skills=skills,
                job_fit=job_fit,
                heuristics=self.heuristics.to_heuristics_list(),
            )

            errors = validate_report(report)
            if errors:
                _log(f"WARNING: Report validation errors: {errors}")
            return report

    def rank(self, job_description: Dict[str, str], reports: List[Dict]) -> Ranking:
        metrics = get_metrics()
        with metrics.time_method("rank"):
            jd_text = self._read_file(job_description["path"])
            jd_parsed = parse_job_description(jd_text)
            return rank_candidates(jd_text, reports, jd_parsed.must_have)

    def cleanup(self):
        if self.temp_dir and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)


def create_interviewer() -> InterviewerSystem:
    return InterviewerSystem()
