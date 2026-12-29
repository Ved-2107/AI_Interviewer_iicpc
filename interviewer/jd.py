"""Job description parser: extracts requirements with IDs."""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Optional
from interviewer.types import ParsedJD


@dataclass
class Requirement:
    id: str
    text: str
    is_must_have: bool
    category: Optional[str] = None
    raw_quote: str = ""


HEADING_PATTERN = re.compile(r'^(#+)\s+(.+)$')
BULLET_PATTERN = re.compile(r'^[-*\u2022][ \t]+(\S.*)$')
MUST_HEADER_PATTERN = re.compile(r'^(?:must\s*have|required(?:\s+skills)?|essential)\s*:?\s*$', re.IGNORECASE)
NICE_HEADER_PATTERN = re.compile(r'^(?:nice\s*to\s*have|good\s*to\s*have|preferred|bonus|plus|desirable)\s*:?\s*$', re.IGNORECASE)

REQ_SECTION_KEYWORDS = ('requirement', 'qualification', 'must have', 'nice to have', 'good to have')
MUST_HAVE_KEYWORDS = ['must', 'required', 'essential', 'mandatory', 'need', 'have to']
NICE_TO_HAVE_KEYWORDS = ['nice', 'preferred', 'bonus', 'plus', 'advantage', 'desirable', 'good to have']


def _parse_requirements_internal(jd_text: str) -> List[Requirement]:
    """Parse bullets only from Requirements/Qualifications sections (matching harness rules).
    Joins wrapped multi-line bullets with a single space and preserves exact raw_quote.
    """
    lines = jd_text.split('\n')

    # First pass: collect lines inside requirements-like headings (if any exist)
    section_lines: List[tuple[str, str, bool]] = []  # (line, current_section, in_nice_sub)
    has_req_section = False
    section_level: Optional[int] = None
    current_section = ""
    in_nice_sub = False

    for line in lines:
        stripped = line.strip()
        heading_match = HEADING_PATTERN.match(stripped)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            if section_level is not None and level <= section_level:
                section_level = None
                in_nice_sub = False
            lower_title = title.lower()
            if section_level is None and any(kw in lower_title for kw in REQ_SECTION_KEYWORDS):
                section_level = level
                current_section = lower_title
                has_req_section = True
                in_nice_sub = any(kw in lower_title for kw in ('nice', 'preferred', 'bonus', 'good to have'))
            continue

        if section_level is not None:
            if MUST_HEADER_PATTERN.match(stripped):
                in_nice_sub = False
                continue
            if NICE_HEADER_PATTERN.match(stripped):
                in_nice_sub = True
                continue
            section_lines.append((line, current_section, in_nice_sub))

    # Fallback if JD has no Requirements heading
    if not has_req_section:
        section_lines = []
        in_nice_sub = False
        cur_sec = ""
        for line in lines:
            stripped = line.strip()
            heading_match = HEADING_PATTERN.match(stripped)
            if heading_match:
                cur_sec = heading_match.group(2).strip().lower()
                in_nice_sub = any(kw in cur_sec for kw in ('nice', 'preferred', 'bonus', 'good to have'))
                continue
            if MUST_HEADER_PATTERN.match(stripped):
                in_nice_sub = False
                continue
            if NICE_HEADER_PATTERN.match(stripped):
                in_nice_sub = True
                continue
            section_lines.append((line, cur_sec, in_nice_sub))

    # Join wrapped bullets
    items: List[tuple[str, str, str, bool]] = []  # (text, raw_bullet_line, section, is_nice)
    wrapped = False
    for raw_line, sec, nice_flag in section_lines:
        stripped = raw_line.strip()
        bullet_match = BULLET_PATTERN.fullmatch(stripped)
        if bullet_match:
            req_text = bullet_match.group(1).strip()
            items.append((req_text, stripped, sec, nice_flag))
            wrapped = True
        elif wrapped and raw_line[:1] in (' ', '\t') and stripped:
            prev_text, prev_raw, prev_sec, prev_nice = items[-1]
            items[-1] = (prev_text + ' ' + stripped, prev_raw + ' ' + stripped, prev_sec, prev_nice)
        else:
            wrapped = False

    requirements: List[Requirement] = []
    for idx, (req_text, raw_quote, sec, nice_flag) in enumerate(items, 1):
        lower_text = req_text.lower()
        is_must = not nice_flag
        if any(kw in lower_text for kw in NICE_TO_HAVE_KEYWORDS):
            is_must = False
        elif any(kw in lower_text for kw in MUST_HAVE_KEYWORDS):
            is_must = True

        requirements.append(Requirement(
            id=f"R{idx:03d}",
            text=req_text,
            is_must_have=is_must,
            category=sec or None,
            raw_quote=raw_quote,
        ))

    return requirements


def parse_job_description(jd_text: str) -> ParsedJD:
    """Parse job description into structured requirements with IDs."""
    reqs = _parse_requirements_internal(jd_text)
    return ParsedJD(
        requirements=[r.text for r in reqs],
        must_have=[r.text for r in reqs if r.is_must_have],
        nice_to_have=[r.text for r in reqs if not r.is_must_have],
        raw_text=jd_text,
    )


def get_requirement_objects(jd_text: str) -> List[Requirement]:
    """Get full requirement objects with IDs."""
    return _parse_requirements_internal(jd_text)
