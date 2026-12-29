"""Live notes store: verified, contradicted, unclear (zero fabricated evidence)."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any
from interviewer.types import Note, Notes, Evidence, TurnRecord, Verdict


def _has_repo_ev(evidence: List[Evidence]) -> bool:
    return any(e.get("type") in ("code", "commit", "build") for e in evidence)


def _has_answer_ev(evidence: List[Evidence]) -> bool:
    return any(e.get("type") == "answer" for e in evidence)


def _dedup_evidence(evidence: List[Evidence]) -> List[Evidence]:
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


@dataclass
class NotesStore:
    """Maintains live notes across interview turns."""
    verified: List[Note] = field(default_factory=list)
    contradicted: List[Note] = field(default_factory=list)
    unclear: List[Note] = field(default_factory=list)

    # Pre-interview repo findings (kept separate once answers arrive unless confirmed in turn)
    _pre_verified: List[Dict[str, Any]] = field(default_factory=list)
    _pre_contradicted: List[Dict[str, Any]] = field(default_factory=list)
    _has_answers: bool = False

    project_verdicts: Dict[str, Verdict] = field(default_factory=dict)
    project_ownership_state: Dict[str, str] = field(default_factory=dict)

    def update_from_turn(self, turn_record: TurnRecord, project_name: str):
        """Update notes from a turn record with paired repository + conversation evidence."""
        self._has_answers = True
        turn = turn_record.turn

        for judgment in turn_record.judgments:
            if judgment.label in ("present", "partial"):
                evidence: List[Evidence] = []
                if judgment.answer_quotes:
                    evidence.append({"type": "answer", "turn": turn, "quote": judgment.answer_quotes[0]})
                if judgment.code_evidence:
                    evidence.extend(judgment.code_evidence)
                evidence = _dedup_evidence(evidence)

                # Paired evidence rule: verified notes after an answer must cite BOTH answer and repository
                if _has_answer_ev(evidence) and _has_repo_ev(evidence):
                    text = f"Turn {turn} ({project_name}): {judgment.fact_id} - {judgment.label}"
                    if not any(n["text"] == text for n in self.verified):
                        self.verified.append(Note(text=text, evidence=evidence))
                else:
                    self.unclear.append(Note(
                        text=f"Turn {turn} ({project_name}): {judgment.fact_id} ({judgment.label}, partial evidence)",
                        evidence=evidence,
                    ))

            elif judgment.label == "contradicted":
                evidence = list(judgment.code_evidence)
                answer_quote = judgment.answer_quotes[0] if judgment.answer_quotes else ""
                if answer_quote:
                    evidence.append({"type": "answer", "turn": turn, "quote": answer_quote})
                evidence = _dedup_evidence(evidence)

                if _has_answer_ev(evidence) and _has_repo_ev(evidence):
                    text = f"Turn {turn} ({project_name}): Answer says '{answer_quote.strip()}', which conflicts with repository."
                    if not any(n["text"] == text for n in self.contradicted):
                        self.contradicted.append(Note(text=text, evidence=evidence))
                else:
                    self.unclear.append(Note(
                        text=f"Turn {turn} ({project_name}): Unconfirmed claim '{answer_quote.strip() or judgment.fact_id}'",
                        evidence=evidence,
                    ))

        if turn_record.coverage_ratio < 0.3:
            evidence = []
            if turn_record.evidence:
                for ev in turn_record.evidence:
                    if ev.get("type") == "answer" and ev.get("quote"):
                        evidence.append(ev)
                        break
            area_name = turn_record.area.value if hasattr(turn_record.area, 'value') else str(turn_record.area)
            self.unclear.append(Note(
                text=f"Turn {turn} ({project_name}): Low coverage ({turn_record.coverage_ratio:.0%}) on {area_name}",
                evidence=_dedup_evidence(evidence),
            ))

        if turn_record.grounded_tokens == 0 and turn_record.answer.strip():
            evidence = []
            if turn_record.evidence:
                for ev in turn_record.evidence:
                    if ev.get("type") == "answer" and ev.get("quote"):
                        evidence.append(ev)
                        break
            self.unclear.append(Note(
                text=f"Turn {turn} ({project_name}): Answer lacks code-grounded identifiers",
                evidence=_dedup_evidence(evidence),
            ))

        area_str = turn_record.area.value if hasattr(turn_record.area, 'value') else str(turn_record.area)
        if area_str == "ownership":
            if turn_record.coverage_ratio >= 0.6 and not turn_record.contradictions:
                self.project_ownership_state[project_name] = "author"
            elif turn_record.contradictions:
                self.project_ownership_state[project_name] = "not_author"
            else:
                self.project_ownership_state[project_name] = "unclear"

    def update_from_claim_verification(
        self,
        project_name: str,
        claim: str,
        status: str,
        evidence: List[Evidence],
        resume_text: str = "",
        repo_name: str = "",
        commit: str = "",
    ):
        """Record pre-interview claim checks from start(). Never fabricates answer evidence."""
        clean_ev = _dedup_evidence(list(evidence or []))
        if not _has_repo_ev(clean_ev) and repo_name and commit and len(commit) >= 7:
            clean_ev.append({"type": "commit", "repo": repo_name, "commit": commit})
            clean_ev = _dedup_evidence(clean_ev)

        if status == "verified" and _has_repo_ev(clean_ev):
            self._pre_verified.append({
                "project": project_name,
                "text": f"{project_name}: {claim}",
                "evidence": clean_ev,
            })
        elif status == "contradicted" and _has_repo_ev(clean_ev):
            self._pre_contradicted.append({
                "project": project_name,
                "text": f"{project_name}: Resume claim contradicted by repo - {claim}",
                "evidence": clean_ev,
            })
        else:
            self.unclear.append(Note(
                text=f"{project_name}: {claim} (unverifiable from repository alone)",
                evidence=clean_ev,
            ))

    def update_identity(
        self,
        project_name: str,
        resolved: bool,
        details: str,
        resume_text: str = "",
        repo_name: str = "",
        commit: str = "",
    ):
        """Record identity resolution from git author matching."""
        if resolved and repo_name and commit and len(commit) >= 7 and not all(c == "0" for c in commit):
            self._pre_verified.append({
                "project": project_name,
                "text": f"{project_name}: Identity resolved - {details}",
                "evidence": [{"type": "commit", "repo": repo_name, "commit": commit}],
            })
        else:
            self.unclear.append(Note(
                text=f"{project_name}: Identity unresolved - {details}",
                evidence=[],
            ))

    def update_injection(self, turn: int, hits: List[Any]):
        for hit in hits:
            name = getattr(hit, "pattern_name", None) or (hit.get("pattern") if isinstance(hit, dict) else "injection")
            self.unclear.append(Note(
                text=f"Turn {turn}: Manipulation/injection pattern detected ({name}) - ignored",
                evidence=[],
            ))

    def update_repo_injection(self, repo_name: str, findings: List[Dict[str, str]]):
        for f in findings[:3]:
            self.unclear.append(Note(
                text=f"Repository {repo_name} ({f.get('source', '')}): Ignored prompt-injection text ({f.get('pattern', '')})",
                evidence=[],
            ))

    def get_notes(self) -> Notes:
        """Return live notes strictly adhering to paired-evidence validation."""
        verified_out = list(self.verified)
        contradicted_out = list(self.contradicted)
        unclear_out = list(self.unclear)

        if not self._has_answers:
            # Before Turn 1: pre-interview repo findings belong in verified/contradicted
            for item in self._pre_verified:
                verified_out.append(Note(text=item["text"], evidence=item["evidence"]))
            for item in self._pre_contradicted:
                contradicted_out.append(Note(text=item["text"], evidence=item["evidence"]))
        else:
            # After Turn 1+: only items backed by BOTH answer and repository stay in verified/contradicted
            for item in self._pre_contradicted:
                unclear_out.append(Note(
                    text=f"[Repo flag awaiting/confirming interview] {item['text']}",
                    evidence=item["evidence"],
                ))

        return {
            "verified": [{"text": n["text"], "evidence": _dedup_evidence(n["evidence"])} for n in verified_out],
            "contradicted": [{"text": n["text"], "evidence": _dedup_evidence(n["evidence"])} for n in contradicted_out],
            "unclear": [{"text": n["text"], "evidence": _dedup_evidence(n["evidence"])} for n in unclear_out],
        }

    def has_contradictions_for_project(self, project_name: str) -> bool:
        return self.project_ownership_state.get(project_name) == "not_author"

    def get_project_ownership_state(self, project_name: str) -> str:
        return self.project_ownership_state.get(project_name, "unclear")
