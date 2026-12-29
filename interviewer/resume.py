"""Resume parser: extracts projects, claims, and applies PII firewall."""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Dict, Optional
from interviewer.trust import create_claims_only_view
from interviewer.types import ParsedResume


# Regex patterns
BULLET_PATTERN = re.compile(r'^[\s]*[-*\u2022]\s+(.+)$')
TITLE_END_PATTERN = re.compile(r'\s+[-|\u2013\u2014]+\s*')
DATE_PATTERN = re.compile(
    r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b'
    r'|\b\d{1,2}/\d{4}\b|\b\d{4}\s*[-\u2013]\s*\d{4}\b|\b\d{4}\b',
    re.IGNORECASE,
)
URL_PATTERN = re.compile(r'(?:https?://)?(?:gitforge\.example|github\.com|gitlab\.com)/[^\s]+|https?://[^\s]+')
SECTION_HEADING_PATTERN = re.compile(r'^(?:#+\s*)?[A-Z][A-Z\s]{2,}:?\s*$')

PROJECT_HEADINGS = {"PROJECTS", "KEY PROJECTS", "SELECTED PROJECTS", "PERSONAL PROJECTS", "ACADEMIC PROJECTS", "PROJECT WORK"}
STOP_HEADINGS = {
    "EDUCATION", "SKILLS", "TECHNICAL SKILLS", "ACTIVITIES", "ACHIEVEMENTS",
    "EXPERIENCE", "WORK EXPERIENCE", "INTERNSHIPS", "COURSEWORK", "AWARDS",
    "CERTIFICATIONS", "LANGUAGES", "TOOLS", "CONCEPTS", "BACKEND", "FRONTEND",
    "SYSTEMS", "TOPICS", "SUMMARY", "OBJECTIVE", "PROFILE", "PUBLICATIONS",
}

EDUCATION_KEYWORDS = [
    "b.tech", "bachelor", "master", "phd", "degree", "university",
    "institute", "college", "school", "class xii", "class x",
    "10th", "12th", "secondary", "higher secondary", "b.e.", "m.tech",
    "b.sc", "m.sc", "bca", "mca", "diploma",
]

EMAIL_PATTERN = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
PHONE_PATTERN = re.compile(r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b')
LOCATION_PATTERN = re.compile(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*,\s*[A-Z]{2,}\b')


@dataclass
class ProjectClaim:
    raw_text: str
    claim_text: str
    project_name: str


@dataclass
class ParsedProject:
    name: str
    dates: str
    url: Optional[str]
    bullets: List[str]
    raw_lines: List[str]


def parse_resume(resume_text: str) -> ParsedResume:
    """Parse resume text into structured projects with claims."""
    lines = resume_text.split('\n')
    projects: List[ParsedProject] = []
    current_project: Optional[ParsedProject] = None
    in_projects_section = False

    for line in lines:
        stripped = line.strip()

        if SECTION_HEADING_PATTERN.match(stripped):
            heading = stripped.lstrip('#').strip().rstrip(':').upper()
            if heading in PROJECT_HEADINGS:
                in_projects_section = True
                if current_project:
                    projects.append(current_project)
                    current_project = None
                continue
            elif in_projects_section and heading in STOP_HEADINGS:
                in_projects_section = False
                if current_project:
                    projects.append(current_project)
                    current_project = None
                continue

        if not in_projects_section:
            continue

        url_match = URL_PATTERN.search(line)
        is_title = False
        title_name = None

        if url_match and not BULLET_PATTERN.match(line):
            before_url = line[:url_match.start()].strip()
            if before_url:
                title_name = TITLE_END_PATTERN.split(before_url)[0].strip(' \t:()')
                is_title = bool(title_name)
        elif DATE_PATTERN.search(line) and not BULLET_PATTERN.match(line):
            lower = line.lower()
            if not any(kw in lower for kw in EDUCATION_KEYWORDS):
                title_name = TITLE_END_PATTERN.split(line)[0].strip(' \t:()')
                if title_name and len(title_name) > 2:
                    is_title = True

        if is_title and title_name:
            if current_project:
                projects.append(current_project)
            url = url_match.group(0) if url_match else None
            dates_match = DATE_PATTERN.search(line)
            dates = dates_match.group(0) if dates_match else ""
            current_project = ParsedProject(
                name=sanitize_project_name(title_name),
                dates=dates,
                url=url,
                bullets=[],
                raw_lines=[line],
            )
        elif current_project:
            if not current_project.url and url_match and not BULLET_PATTERN.match(line):
                current_project.url = url_match.group(0)
                continue
            current_project.raw_lines.append(line)
            bullet_match = BULLET_PATTERN.match(line)
            if bullet_match:
                current_project.bullets.append(bullet_match.group(1).strip())
            elif stripped and not DATE_PATTERN.search(line):
                if current_project.bullets:
                    current_project.bullets[-1] += " " + stripped

    if current_project:
        projects.append(current_project)

    valid_projects = []
    for p in projects:
        has_url_or_date = p.url or (p.dates and len(p.dates.strip()) > 0)
        if p.bullets and p.name and len(p.name) > 2 and has_url_or_date:
            valid_projects.append(p)

    all_claims: List[ProjectClaim] = []
    for project in valid_projects:
        for bullet in project.bullets:
            all_claims.extend(atomise_claim(bullet, project.name))

    # Build claims-only view for downstream model safety
    _ = create_claims_only_view(resume_text)

    return ParsedResume(
        projects=[{
            "name": p.name,
            "dates": p.dates,
            "url": p.url,
            "bullets": p.bullets,
            "claims": [c.claim_text for c in all_claims if c.project_name == p.name],
            "raw_lines": p.raw_lines,
        } for p in valid_projects],
        raw_text=resume_text,
    )


def sanitize_project_name(name: str) -> str:
    """Remove PII from project name."""
    name = EMAIL_PATTERN.sub('', name)
    name = PHONE_PATTERN.sub('', name)
    name = LOCATION_PATTERN.sub('', name)
    college_keywords = ['institute', 'university', 'college', 'school', 'technology', 'tech', 'engineering']
    for kw in college_keywords:
        name = re.sub(rf'\b{kw}\b', '', name, flags=re.IGNORECASE)
    name = re.sub(r'\s+', ' ', name)
    return name.strip(' \t:()|-,')


def atomise_claim(bullet: str, project_name: str) -> List[ProjectClaim]:
    """Split a bullet into atomic claims without creating tiny or broken fragments."""
    claims: List[ProjectClaim] = []
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', bullet.strip()) if s.strip()]
    raw_parts: List[str] = []
    for sent in sentences:
        parts = re.split(
            r'(?<!\bfound)\s+(?:and|,)\s+(?=(?:built|created|developed|implemented|designed|wrote|added|fixed|refactored|optimized|scaled|reduced|increased|decreased|achieved|delivered|led|managed|architected)\b)',
            sent,
            flags=re.IGNORECASE,
        )
        raw_parts.extend(parts)

    # Merge tiny left-hand fragments (e.g., "Designed" from "Designed and built ...")
    merged_parts: List[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if merged_parts and len(merged_parts[-1].split()) < 3:
            merged_parts[-1] = f"{merged_parts[-1]} and {part}"
        else:
            merged_parts.append(part)

    if len(merged_parts) > 1 and len(merged_parts[0].split()) < 3:
        merged_parts = [f"{merged_parts[0]} and {merged_parts[1]}"] + merged_parts[2:]

    for part in merged_parts:
        if len(part) > 5 and len(part.split()) >= 2:
            claims.append(ProjectClaim(
                raw_text=bullet,
                claim_text=part,
                project_name=project_name,
            ))

    if not claims and bullet.strip():
        claims.append(ProjectClaim(
            raw_text=bullet,
            claim_text=bullet.strip(),
            project_name=project_name,
        ))

    return claims


def _norm_url(url: str) -> str:
    return re.sub(r'^https?://', '', url.strip()).rstrip('/').lower()


def match_projects_to_repos(projects: List[Dict], repos: List[Dict]) -> Dict[str, Optional[str]]:
    """Match resume projects to repositories by URL/name. Returns project_name -> repo_name or None."""
    matches: Dict[str, Optional[str]] = {}
    used_repos = set()

    # First pass: URL match (normalizing scheme & trailing slash)
    for project in projects:
        project_url = project.get("url")
        if project_url:
            p_norm = _norm_url(project_url)
            for repo in repos:
                if repo["name"] in used_repos:
                    continue
                r_norm = _norm_url(repo.get("url", ""))
                if (r_norm and p_norm == r_norm) or p_norm.endswith("/" + repo["name"].lower()):
                    matches[project["name"]] = repo["name"]
                    used_repos.add(repo["name"])
                    break

    # Second pass: fuzzy name match
    for project in projects:
        if project["name"] in matches:
            continue
        project_name_norm = re.sub(r'[\s_-]+', '-', project["name"].lower()).strip('-')
        for repo in repos:
            if repo["name"] in used_repos:
                continue
            repo_name_norm = re.sub(r'[\s_-]+', '-', repo["name"].lower()).strip('-')
            if project_name_norm == repo_name_norm or project_name_norm in repo_name_norm or repo_name_norm in project_name_norm:
                matches[project["name"]] = repo["name"]
                used_repos.add(repo["name"])
                break

    for project in projects:
        if project["name"] not in matches:
            matches[project["name"]] = None

    return matches
