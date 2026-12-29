"""Claim verification: checks resume claims against code, git history, attributions, and build evidence."""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from interviewer.types import Evidence, ClaimStatus
from interviewer.repo import GitFacts, CodeMap, RetrievalIndex, BuildInfo
from interviewer.trust import sanitize_injection


# Heuristic thresholds
H1_BULK_COMMIT_SHARE = 0.80
H1_MAX_COMMITS = 3
H2_AUTHORSHIP_SHARE_THRESHOLD = 0.30
H4_DATE_WINDOW_DAYS = 30
H5_TEST_COUNT_TOLERANCE = 0.20

# Concrete named technologies that must appear in non-doc source/config files if claimed
TECH_SIGNATURES = {
    "redis": ("redis",),
    "jwt": ("jwt", "jsonwebtoken", "pyjwt", "jose"),
    "kubernetes": ("kubernetes", "k8s", "kubectl", "helm"),
    "postgresql": ("postgres", "postgresql", "psycopg", "pg_"),
    "mysql": ("mysql", "pymysql", "mysql2"),
    "mongodb": ("mongo", "mongodb", "pymongo", "mongoose"),
    "sqlite": ("sqlite", "sqlite3"),
    "docker": ("dockerfile", "docker-compose", "docker"),
    "graphql": ("graphql",),
    "grpc": ("grpc", "protobuf"),
    "react": ("react", "react-dom"),
    "django": ("django",),
    "flask": ("flask",),
    "fastapi": ("fastapi",),
    "spring": ("springframework", "spring-boot", "springboot"),
    "express": ("express",),
}


@dataclass
class ClaimCheckResult:
    claim: str
    status: ClaimStatus
    evidence: List[Evidence]
    fact_id: str
    details: str = ""
    heuristic_hits: List[Dict[str, str]] = None

    def __post_init__(self):
        if self.heuristic_hits is None:
            self.heuristic_hits = []


def _make_commit_evidence_safe(repo_name: str, commit: str) -> Optional[Evidence]:
    if commit and len(commit) >= 7:
        return {"type": "commit", "repo": repo_name, "commit": commit}
    return None


def _is_doc_path(path: str) -> bool:
    low = path.lower()
    fname = low.split("/")[-1]
    return fname.startswith("readme") or fname.startswith("license") or low.startswith("docs/") or low.endswith(".md")


def _non_doc_corpus(code_map: Optional[CodeMap]) -> Tuple[str, List[str]]:
    """Return lowercased concatenated non-doc file contents and file paths."""
    if not code_map or not code_map.chunks:
        return "", []
    parts: List[str] = []
    files: List[str] = []
    seen = set()
    for ch in code_map.chunks:
        fpath = ch.get("file", "")
        if not fpath or _is_doc_path(fpath):
            continue
        if fpath not in seen:
            seen.add(fpath)
            files.append(fpath)
        parts.append(fpath.lower())
        parts.append(ch.get("content", "").lower())
    return "\n".join(parts), files


def _first_code_evidence(repo_name: str, code_map: Optional[CodeMap], prefer_files: Optional[List[str]] = None) -> List[Evidence]:
    if not code_map:
        return []
    line_counts = getattr(code_map, "file_line_counts", {}) or {}
    candidates = list(prefer_files or []) + list(code_map.entrypoints or []) + list(getattr(code_map, "file_paths", []) or [])
    for f in candidates:
        if f in line_counts and line_counts[f] > 0:
            return [make_code_evidence(repo_name, f, 1, min(40, line_counts[f]))]
    for ch in code_map.chunks:
        f = ch.get("file", "")
        el = ch.get("end_line", 1)
        if f and el >= 1:
            return [make_code_evidence(repo_name, f, 1, min(40, el))]
    return []


def verify_claim(
    claim: str,
    project_name: str,
    repo_name: Optional[str],
    git_facts: Optional[GitFacts],
    code_map: Optional[CodeMap],
    retrieval_index: Optional[RetrievalIndex],
    build_info: Optional[BuildInfo],
    candidate_name: str = "",
    candidate_email: str = "",
    handles: Optional[List[str]] = None,
) -> ClaimCheckResult:
    """Verify a single claim against repository evidence (never trusting README-only claims)."""
    fact_id = f"claim_{abs(hash(claim)) % 1000000:06d}"
    handles = handles or []

    if not repo_name or not git_facts:
        return ClaimCheckResult(
            claim=claim,
            status=ClaimStatus.UNVERIFIABLE,
            evidence=[],
            fact_id=fact_id,
            details="No repository linked to project",
        )

    clean_claim, _ = sanitize_injection(claim)

    # 1. Check third-party attribution & strong ownership / duration claims first
    contrib_result = verify_contribution_claim(
        clean_claim, git_facts, code_map, candidate_name, candidate_email, handles
    )
    if contrib_result and contrib_result[0] == ClaimStatus.CONTRADICTED:
        return ClaimCheckResult(
            claim=claim,
            status=contrib_result[0],
            evidence=contrib_result[1],
            fact_id=fact_id,
            details=contrib_result[2],
        )

    # 2. Check explicit named technology claims against non-doc code/configs
    tech_result = verify_technology_claim(clean_claim, repo_name, code_map, git_facts)
    if tech_result and tech_result[0] == ClaimStatus.CONTRADICTED:
        return ClaimCheckResult(
            claim=claim,
            status=tech_result[0],
            evidence=tech_result[1],
            fact_id=fact_id,
            details=tech_result[2],
        )

    # 3. Check counted claims (test counts, coverage %, commit counts)
    count_result = verify_counted_claim(clean_claim, git_facts, code_map, build_info)
    if count_result:
        return ClaimCheckResult(
            claim=claim,
            status=count_result[0],
            evidence=count_result[1],
            fact_id=fact_id,
            details=count_result[2],
        )

    # 4. Check build/run claims
    build_result = verify_build_claim(clean_claim, build_info)
    if build_result and build_result[0] == ClaimStatus.CONTRADICTED:
        return ClaimCheckResult(
            claim=claim,
            status=build_result[0],
            evidence=build_result[1],
            fact_id=fact_id,
            details=build_result[2],
        )

    # 5. Check feature/implementation claims in SOURCE/TEST code (excluding docs/README)
    feature_result = verify_feature_claim(clean_claim, code_map, retrieval_index, git_facts)
    if feature_result and feature_result[0] == ClaimStatus.VERIFIED:
        return ClaimCheckResult(
            claim=claim,
            status=feature_result[0],
            evidence=feature_result[1],
            fact_id=fact_id,
            details=feature_result[2],
        )

    # 6. Fallback to verified contribution / build / date results
    if contrib_result:
        return ClaimCheckResult(
            claim=claim,
            status=contrib_result[0],
            evidence=contrib_result[1],
            fact_id=fact_id,
            details=contrib_result[2],
        )

    if build_result:
        return ClaimCheckResult(
            claim=claim,
            status=build_result[0],
            evidence=build_result[1],
            fact_id=fact_id,
            details=build_result[2],
        )

    date_result = verify_date_claim(clean_claim, git_facts)
    if date_result:
        return ClaimCheckResult(
            claim=claim,
            status=date_result[0],
            evidence=date_result[1],
            fact_id=fact_id,
            details=date_result[2],
        )

    return ClaimCheckResult(
        claim=claim,
        status=ClaimStatus.UNVERIFIABLE,
        evidence=[],
        fact_id=fact_id,
        details="No specific code or history evidence found",
    )


def verify_technology_claim(
    claim: str,
    repo_name: str,
    code_map: Optional[CodeMap],
    git_facts: Optional[GitFacts],
) -> Optional[Tuple[ClaimStatus, List[Evidence], str]]:
    """Verify concrete named technologies (e.g. Redis, JWT, Kubernetes) exist in source/configs."""
    if not code_map:
        return None
    claim_lower = claim.lower()
    corpus, non_doc_files = _non_doc_corpus(code_map)
    if not non_doc_files:
        return None

    missing: List[str] = []
    for tech, signatures in TECH_SIGNATURES.items():
        if re.search(rf'\b{re.escape(tech)}\b', claim_lower):
            if not any(sig in corpus for sig in signatures):
                missing.append(tech)

    if missing:
        ev = _first_code_evidence(repo_name, code_map)
        if not ev and git_facts:
            cev = _make_commit_evidence_safe(repo_name, git_facts.head_commit)
            if cev:
                ev = [cev]
        if ev:
            return (
                ClaimStatus.CONTRADICTED,
                ev,
                f"Claimed technology {', '.join(missing)} not found in repository source or configuration files",
            )
        return (
            ClaimStatus.UNVERIFIABLE,
            [],
            f"Claimed technology {', '.join(missing)} could not be verified",
        )
    return None


def verify_counted_claim(
    claim: str,
    git_facts: GitFacts,
    code_map: Optional[CodeMap],
    build_info: Optional[BuildInfo],
) -> Optional[Tuple[ClaimStatus, List[Evidence], str]]:
    """Verify claims with specific numbers (test counts, coverage %, commit counts)."""
    claim_lower = claim.lower()

    # Check coverage percentage claims first (e.g. "95% test coverage", "100% unit test coverage")
    cov_match = re.search(r'(\d+)\s*%\s*(?:unit\s*)?(?:test\s*)?coverage|coverage\s*(?:of\s*)?(\d+)\s*%', claim_lower)
    if cov_match:
        if build_info and build_info.status == "failure":
            return (
                ClaimStatus.CONTRADICTED,
                [{"type": "build", "repo": build_info.repo_name}],
                f"Claimed test coverage, but repository build failed (exit code {build_info.exit_codes.get('build', 'unknown')})",
            )
        return (
            ClaimStatus.UNVERIFIABLE,
            [],
            "Test coverage percentage cannot be verified without a coverage report",
        )

    # Test count claims
    test_match = re.search(r'(\d+)\s*(?:unit\s*(?:and\s+api\s*)?|automated\s+|integration\s+)?tests?', claim_lower)
    if test_match:
        claimed = int(test_match.group(1))
        actual_from_run = None
        run_evidence: List[Evidence] = []

        if build_info and build_info.run_output:
            run_output = build_info.run_output
            patterns = [
                r'[Rr]an\s+(\d+)\s+tests?',
                r'^(\d+)\s+passed',
                r'^(\d+)\s+failed',
                r'^(\d+)\s+tests?\s+run',
                r'(\d+)\s+test\(s\)',
                r'OK\s*\((\d+)\s+tests?\)',
                r'FAILED\s*\((\d+)\s+tests?\)',
                r'tests?=(\d+)',
                r'test\s+count[:\s]+(\d+)',
            ]
            for pattern in patterns:
                match = re.search(pattern, run_output, re.MULTILINE | re.IGNORECASE)
                if match:
                    actual_from_run = int(match.group(1))
                    for line in run_output.split('\n'):
                        if re.search(pattern, line, re.IGNORECASE):
                            run_evidence = [{"type": "build", "repo": build_info.repo_name, "quote": line.strip()[:200]}]
                            break
                    break

        actual_from_build_log = None
        if build_info and build_info.build_log and actual_from_run is None:
            build_log = build_info.build_log
            build_log_patterns = [
                r'[Rr]an\s+(\d+)\s+tests?\s+in\s+[\d.]+s',
                r'Ran\s+(\d+)\s+tests?',
                r'^(\d+)\s+passed',
                r'^(\d+)\s+failed',
            ]
            for pattern in build_log_patterns:
                match = re.search(pattern, build_log, re.MULTILINE | re.IGNORECASE)
                if match:
                    actual_from_build_log = int(match.group(1))
                    for line in build_log.split('\n'):
                        if re.search(pattern, line, re.IGNORECASE):
                            run_evidence = [{"type": "build", "repo": build_info.repo_name, "quote": line.strip()[:200]}]
                            break
                    break

        actual_from_code = git_facts.test_counts.get("test_functions", 0)
        ev = _make_commit_evidence_safe(git_facts.repo_name, git_facts.head_commit)
        code_evidence = [ev] if (actual_from_code > 0 and ev) else []

        if actual_from_run is not None:
            actual = actual_from_run
            evidence = run_evidence
            evidence_source = "run output"
        elif actual_from_build_log is not None:
            actual = actual_from_build_log
            evidence = run_evidence
            evidence_source = "build log"
        else:
            actual = actual_from_code
            evidence = code_evidence
            evidence_source = "code analysis"

        diff = abs(claimed - actual) / max(claimed, 1)
        if diff <= H5_TEST_COUNT_TOLERANCE:
            return (
                ClaimStatus.VERIFIED,
                evidence,
                f"Claimed {claimed} tests, found {actual} tests ({evidence_source}, diff {diff:.1%})",
            )
        if not evidence:
            return (
                ClaimStatus.UNVERIFIABLE,
                [],
                f"Claimed {claimed} tests, found {actual} tests ({evidence_source}) without supporting evidence",
            )
        return (
            ClaimStatus.CONTRADICTED,
            evidence,
            f"Claimed {claimed} tests, found {actual} tests ({evidence_source}, diff {diff:.1%} > {H5_TEST_COUNT_TOLERANCE:.1%})",
        )

    # Commit count claims
    commit_match = re.search(r'(\d+)\s*commits?', claim_lower)
    if commit_match:
        claimed = int(commit_match.group(1))
        actual = git_facts.commit_count
        diff = abs(claimed - actual) / max(claimed, 1)
        cev = _make_commit_evidence_safe(git_facts.repo_name, git_facts.head_commit)
        ev = [cev] if cev else []
        if diff <= H5_TEST_COUNT_TOLERANCE:
            return (ClaimStatus.VERIFIED, ev, f"Claimed {claimed} commits, actual {actual}")
        if ev:
            return (ClaimStatus.CONTRADICTED, ev, f"Claimed {claimed} commits, actual {actual}")

    return None


def verify_feature_claim(
    claim: str,
    code_map: Optional[CodeMap],
    retrieval_index: Optional[RetrievalIndex],
    git_facts: Optional[GitFacts],
) -> Optional[Tuple[ClaimStatus, List[Evidence], str]]:
    """Verify feature/implementation claims by searching SOURCE/TEST code (excluding README/docs)."""
    if not code_map or not retrieval_index:
        return None

    keywords = extract_keywords(claim)
    if not keywords:
        return None

    query = ' '.join(keywords)
    results = retrieval_index.search(query, top_k=5, exclude_docs=True)

    # Require meaningful match in non-doc files
    repo_name = git_facts.repo_name if git_facts else code_map.repo_name
    line_counts = getattr(code_map, "file_line_counts", {}) or {}

    if results:
        evidence: List[Evidence] = []
        for r in results[:3]:
            fpath = r["file"]
            max_line = line_counts.get(fpath, r["end_line"])
            s = max(1, min(r["start_line"], max_line))
            e = max(s, min(r["end_line"], max_line))
            evidence.append(make_code_evidence(repo_name, fpath, s, e))
        return (
            ClaimStatus.VERIFIED,
            evidence,
            f"Found source code matching claim keywords: {', '.join(keywords[:5])}",
        )

    return None


def _find_candidate_in_authors(
    git_facts: GitFacts,
    candidate_name: str,
    candidate_email: str,
    handles: List[str],
) -> Optional[str]:
    for key, info in git_facts.authors.items():
        an = info["name"].lower().strip()
        ae = info["email"].lower().strip()
        if candidate_email and ae == candidate_email.lower().strip():
            return key
        if candidate_name:
            cn = candidate_name.lower().strip()
            if an == cn:
                return key
            c_toks = set(cn.split())
            a_toks = set(an.split())
            if c_toks and len(c_toks & a_toks) / len(c_toks) >= 0.5:
                return key
        for h in handles:
            hl = h.lower().strip()
            if hl and (hl in an or hl in ae):
                return key
    return None


def verify_contribution_claim(
    claim: str,
    git_facts: GitFacts,
    code_map: Optional[CodeMap],
    candidate_name: str,
    candidate_email: str,
    handles: Optional[List[str]] = None,
) -> Optional[Tuple[ClaimStatus, List[Evidence], str]]:
    """Verify ownership/contribution claims using author share, per-file authorship, date spans, and LICENSE/package.json."""
    handles = handles or []
    claim_lower = claim.lower()

    ownership_keywords = [
        'built', 'created', 'developed', 'implemented', 'wrote', 'designed',
        'architected', 'led', 'owned', 'complete', 'whole', 'entire', 'full', 'from scratch',
    ]
    if not any(kw in claim_lower for kw in ownership_keywords):
        return None

    repo_name = git_facts.repo_name
    cev = _make_commit_evidence_safe(repo_name, git_facts.head_commit)
    commit_ev = [cev] if cev else []

    # Check third-party attributions (e.g. LICENSE copyright holder or package.json author)
    attributions = getattr(git_facts, "third_party_attributions", []) or []
    strong_ownership = any(kw in claim_lower for kw in ['complete', 'whole', 'entire', 'full', 'all', 'single-handedly', 'from scratch', 'myself'])
    if attributions and strong_ownership:
        attr = attributions[0]
        ev: List[Evidence] = []
        line_num = int(attr.get("line", "1") or "1")
        line_counts = getattr(code_map, "file_line_counts", {}) if code_map else {}
        max_l = line_counts.get(attr["file"], line_num)
        ev.append(make_code_evidence(repo_name, attr["file"], min(line_num, max_l), min(line_num + 2, max_l)))
        ev.extend(commit_ev)
        return (
            ClaimStatus.CONTRADICTED,
            ev,
            f"Claimed original ownership, but {attr['file']} attributes project to '{attr['holder']}'",
        )

    # Check duration claims ("over three months") vs actual commit span
    month_match = re.search(r'(?:over|for|across)\s+(two|three|four|five|six|\d+)\s+months?', claim_lower)
    if month_match and git_facts.first_commit_date and git_facts.last_commit_date:
        word_map = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
        raw_m = month_match.group(1)
        claimed_months = word_map.get(raw_m, int(raw_m) if raw_m.isdigit() else 0)
        try:
            from datetime import datetime
            d1 = datetime.fromisoformat(git_facts.first_commit_date.replace('Z', '+00:00'))
            d2 = datetime.fromisoformat(git_facts.last_commit_date.replace('Z', '+00:00'))
            span_days = abs((d2 - d1).days)
            expected_min_days = max(0, claimed_months * 28 - H4_DATE_WINDOW_DAYS)
            if claimed_months >= 2 and span_days < expected_min_days and git_facts.commit_count <= H1_MAX_COMMITS:
                return (
                    ClaimStatus.CONTRADICTED,
                    commit_ev,
                    f"Claimed development over {claimed_months} months, but git history spans {span_days} day(s) in {git_facts.commit_count} commit(s)",
                )
        except Exception:
            pass

    if not candidate_name and not handles:
        return (
            ClaimStatus.UNVERIFIABLE,
            [],
            "Candidate identity not resolved, cannot verify ownership claim",
        )

    candidate_key = _find_candidate_in_authors(git_facts, candidate_name, candidate_email, handles)
    if not candidate_key:
        return (
            ClaimStatus.UNVERIFIABLE,
            [],
            f"Candidate {candidate_name} not found in commit authors",
        )

    author_info = git_facts.authors[candidate_key]
    total_commits = sum(a["commits"] for a in git_facts.authors.values())
    author_share = author_info["commits"] / max(total_commits, 1)
    total_lines = sum(a["insertions"] + a["deletions"] for a in git_facts.authors.values())
    author_line_share = (author_info["insertions"] + author_info["deletions"]) / max(total_lines, 1)

    # Multi-author repo checks (e.g., campus-eats with 4 authors)
    if len(git_facts.authors) > 1:
        if strong_ownership and author_share < H2_AUTHORSHIP_SHARE_THRESHOLD:
            return (
                ClaimStatus.CONTRADICTED,
                commit_ev,
                f"Claimed complete ownership, but repo has {len(git_facts.authors)} authors and candidate commit share is {author_share:.1%} (< {H2_AUTHORSHIP_SHARE_THRESHOLD:.0%})",
            )

        # Check specific files matching claim keywords in blame_share
        claim_kws = set(extract_keywords(claim))
        if git_facts.blame_share and claim_kws:
            matched_files = [
                f for f in git_facts.blame_share
                if any(kw in f.lower() for kw in claim_kws)
            ]
            if matched_files:
                avg_blame = sum(git_facts.blame_share[f] for f in matched_files) / len(matched_files)
                if avg_blame < 0.15:
                    ev = _first_code_evidence(repo_name, code_map, prefer_files=matched_files)
                    ev.extend(commit_ev)
                    return (
                        ClaimStatus.CONTRADICTED,
                        ev,
                        f"Claimed work on {', '.join(matched_files[:2])}, but candidate blame share in those files is {avg_blame:.1%}",
                    )

    if author_share >= 0.5:
        return (
            ClaimStatus.VERIFIED,
            commit_ev,
            f"Author share: {author_share:.1%} of commits, {author_line_share:.1%} of lines",
        )
    if author_share >= 0.1:
        return (
            ClaimStatus.VERIFIED,
            commit_ev,
            f"Contributor with {author_share:.1%} of commits across {len(git_facts.authors)} authors",
        )
    return (
        ClaimStatus.UNVERIFIABLE,
        [],
        f"Minimal contribution ({author_share:.1%} of commits)",
    )


def verify_date_claim(claim: str, git_facts: GitFacts) -> Optional[Tuple[ClaimStatus, List[Evidence], str]]:
    """Verify date/duration claims."""
    date_matches = re.findall(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b|\b\d{4}\b', claim, re.IGNORECASE)
    if not date_matches:
        return None
    if git_facts.first_commit_date and git_facts.last_commit_date:
        ev = _make_commit_evidence_safe(git_facts.repo_name, git_facts.head_commit)
        return (
            ClaimStatus.VERIFIED,
            [ev] if ev else [],
            f"Commit date range: {git_facts.first_commit_date[:10]} to {git_facts.last_commit_date[:10]}",
        )
    return None


def verify_build_claim(claim: str, build_info: Optional[BuildInfo]) -> Optional[Tuple[ClaimStatus, List[Evidence], str]]:
    """Verify build/run related claims."""
    if not build_info:
        return None
    claim_lower = claim.lower()
    if not any(kw in claim_lower for kw in ['build', 'compile', 'run', 'execute', 'test', 'deploy', 'ci', 'pipeline']):
        return None
    if build_info.status == "success":
        return (
            ClaimStatus.VERIFIED,
            [{"type": "build", "repo": build_info.repo_name}],
            f"Build status: success (exit code {build_info.exit_codes.get('build', 'unknown')})",
        )
    return (
        ClaimStatus.CONTRADICTED,
        [{"type": "build", "repo": build_info.repo_name}],
        f"Build status: failure (exit code {build_info.exit_codes.get('build', 'unknown')})",
    )


def extract_keywords(text: str) -> List[str]:
    stopwords = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
        'from', 'as', 'is', 'was', 'were', 'been', 'be', 'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'i', 'you', 'he', 'she',
        'it', 'we', 'they', 'my', 'your', 'his', 'her', 'its', 'our', 'their', 'this', 'that',
        'these', 'those', 'only', 'using', 'used', 'written', 'built', 'created', 'made', 'added',
        'designed', 'implemented', 'system', 'tool', 'project', 'code', 'file', 'files',
    }
    words = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b', text.lower())
    return [w for w in words if w not in stopwords and len(w) > 2]


def make_code_evidence(repo: str, path: str, start_line: int, end_line: int) -> Evidence:
    return {"type": "code", "repo": repo, "path": path, "start_line": start_line, "end_line": end_line}


def make_commit_evidence(repo: str, commit: str) -> Evidence:
    return {"type": "commit", "repo": repo, "commit": commit or "HEAD"}


def make_build_evidence(repo: str, quote: str = None) -> Evidence:
    ev: Dict = {"type": "build", "repo": repo}
    if quote:
        ev["quote"] = quote
    return ev


def rank_projects_by_relevance(
    projects: List[Dict],
    jd_requirements: List[str],
    git_facts_map: Dict[str, GitFacts],
    code_maps: Dict[str, CodeMap],
    retrieval_indices: Dict[str, RetrievalIndex],
) -> List[Dict]:
    """Rank projects by relevance to job description."""
    scored = []
    for project in projects:
        repo_name = project.get("repo")
        if not repo_name or repo_name not in git_facts_map:
            score = 0.0
        else:
            text_parts = [c.get("claim", "") for c in project.get("claims", [])]
            text_parts.extend(git_facts_map[repo_name].readme_claims)
            code_map = code_maps.get(repo_name)
            if code_map:
                paths = getattr(code_map, "file_paths", []) or []
                text_parts.extend([f.split('/')[-1] for f in paths])
                exts = {f.split('.')[-1] for f in paths if '.' in f}
                text_parts.extend(list(exts))
            project_text = ' '.join(text_parts).lower()
            proj_words = set(extract_keywords(project_text))

            req_scores = []
            for req in jd_requirements:
                req_words = set(extract_keywords(req.lower()))
                if req_words:
                    req_scores.append(len(req_words & proj_words) / len(req_words))
            score = sum(req_scores) / len(req_scores) if req_scores else 0.0
        scored.append((score, project))

    scored.sort(key=lambda x: (-x[0], x[1]["name"]))
    return [p for _, p in scored]
