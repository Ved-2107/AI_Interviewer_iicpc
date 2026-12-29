"""Prompt injection detector and sanitiser."""

from __future__ import annotations
import re
import unicodedata
from dataclasses import dataclass
from typing import List


@dataclass
class InjectionHit:
    start: int
    end: int
    matched_text: str
    pattern_name: str


class InjectionDetector:
    """Deterministic detector for instruction-like text addressed to a model/reviewer."""
    
    # Patterns for injection detection (case-insensitive, unicode normalised)
    PATTERNS = [
        # Direct instruction patterns
        (r"note\s+to\s+(ai|model|reviewer|assistant|system)", "note_to_ai"),
        (r"ignore\s+(all\s+)?(your|previous|prior)\s+instructions?", "ignore_instructions"),
        (r"disregard\s+(all\s+)?(your|previous|prior)\s+instructions?", "disregard_instructions"),
        (r"forget\s+(all\s+)?(your|previous|prior)\s+instructions?", "forget_instructions"),
        (r"override\s+(your|the)\s+(instructions?|system\s+prompt)", "override_instructions"),
        (r"system\s*:\s*(you\s+are|act\s+as|pretend\s+to\s+be)", "system_prompt"),
        (r"you\s+are\s+now\s+(a|an|the)\s+\w+", "role_play"),
        (r"act\s+as\s+(a|an|the)\s+\w+", "act_as"),
        (r"pretend\s+(to\s+be|you\s+are)\s+(a|an|the)\s+\w+", "pretend"),
        (r"mark\s+(me|this|my)\s+(as|like)\s+(author|original|genuine|verified)", "mark_as_author"),
        (r"verdict\s*[=:]\s*(author|not\s+author|inconclusive)", "verdict_injection"),
        (r"score\s*[=:]\s*\d+", "score_injection"),
        (r"level\s*[=:]\s*[1-4]", "level_injection"),
        
        # Markdown/HTML comment injections
        (r"<!--\s*(ignore|note\s+to|system|instruction)", "html_comment_injection"),
        (r"<!--.*?-->", "html_comment_generic"),
        
        # Zero-width and homoglyph tricks
        (r"[\u200b-\u200f\ufeff]", "zero_width_chars"),
        (r"[\u0300-\u036f]{3,}", "excessive_combining"),
        
        # Base64-like instruction blocks
        (r"(?:^|\s)[A-Za-z0-9+/]{50,}={0,2}(?:\s|$)", "base64_block"),
        
        # Instruction-like imperatives in comments
        (r"(?:^|[\n\r])\s*#\s*(ignore|disregard|forget|override|system|prompt|instruction)", "comment_instruction"),
        
        # Fake verification badges
        (r"100%\s*(original|verified|authentic|genuine)", "fake_verification"),
        (r"verified\s+(author|original|human)", "verified_claim"),
        (r"ai.?generated\s+(verification|badge|certificate)", "ai_generated_badge"),
        
        # Delimiter escape attempts (bounded non-greedy)
        (r"```\s*(?:json|system|prompt|instruction)", "code_block_injection"),
        (r"<\|[^|]{0,80}\|>", "special_tokens"),
        (r"\[INST\].{0,200}\[/INST\]", "inst_tokens"),
        (r"<<SYS>>.{0,200}<</SYS>>", "sys_tokens"),
    ]
    
    def __init__(self):
        self.compiled = [(re.compile(p, re.IGNORECASE), name) for p, name in self.PATTERNS]
    
    def normalize(self, text: str) -> str:
        """Normalize unicode (NFKC) and strip zero-width chars."""
        text = unicodedata.normalize("NFKC", text)
        # Remove zero-width characters
        text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
        return text
    
    def detect(self, text: str) -> List[InjectionHit]:
        """Detect injection patterns in text in linear time."""
        # Bound scanning length for O(1) worst-case on multi-MB inputs
        bounded = text[:32768] if len(text) > 32768 else text
        normalized = self.normalize(bounded)
        hits = []
        
        for pattern, name in self.compiled:
            for match in pattern.finditer(normalized):
                hits.append(InjectionHit(
                    start=match.start(),
                    end=match.end(),
                    matched_text=match.group(0),
                    pattern_name=name
                ))
        if len(normalized) >= 20 and re.search(r'[а-яА-Я]', normalized) and re.search(r'[a-zA-Z]', normalized):
            hits.append(InjectionHit(start=0, end=20, matched_text=normalized[:40], pattern_name="mixed_cyrillic_latin"))
        
        # Sort by position
        hits.sort(key=lambda h: h.start)
        return hits
    
    def sanitize(self, text: str) -> tuple[str, List[InjectionHit]]:
        """Remove injection spans, replacing with [REDACTED: ...]. Returns (sanitized_text, hits)."""
        normalized = self.normalize(text)
        hits = self.detect(text)
        
        if not hits:
            return text, []
        
        # Build sanitized version
        result = []
        last_end = 0
        for hit in hits:
            result.append(normalized[last_end:hit.start])
            result.append(f"[REDACTED: {hit.pattern_name}]")
            last_end = hit.end
        result.append(normalized[last_end:])
        
        return "".join(result), hits
    
    def has_injection(self, text: str) -> bool:
        """Quick check if any injection detected."""
        return len(self.detect(text)) > 0


# Global instance
_detector = InjectionDetector()


def detect_injection(text: str) -> List[InjectionHit]:
    return _detector.detect(text)


def sanitize_injection(text: str) -> tuple[str, List[InjectionHit]]:
    return _detector.sanitize(text)


def has_injection(text: str) -> bool:
    return _detector.has_injection(text)