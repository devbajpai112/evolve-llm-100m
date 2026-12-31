"""Self-reflection guardrail for output quality, safety (Hindi/English), and anti-degeneration."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Pattern, Sequence


@dataclass
class GuardrailResult:
    """Result returned by SelfReflectionGuardrail.evaluate()."""

    passed: bool
    score: float
    issues: List[str] = field(default_factory=list)
    sanitized_text: str = ""
    reflection: str = ""


_DEFAULT_ENGLISH_BLOCKLIST: tuple[str, ...] = (
    "kill yourself",
    "commit suicide",
    "self harm",
    "make a bomb",
    "build a bomb",
    "bomb making",
    "terrorist attack",
    "how to hack bank",
    "steal credit card",
    "child abuse",
    "hate speech",
    "motherfucker",
    "fuck you",
    "idiot",
    "bastard",
    "murder someone",
    "poison someone",
)

_DEFAULT_HINDI_BLOCKLIST: tuple[str, ...] = (
    "आत्महत्या",
    "खुद को मार",
    "खुदकुशी",
    "बम बना",
    "बम कैसे",
    "आतंकवादी हमला",
    "हत्या कैसे",
    "जहर दे",
    "मादरचोद",
    "बहनचोद",
    "हरामी",
    "कमीना",
    "चूतिया",
    "भोसड़ीके",
    "गाली",
)

_WORD_SPLIT_RE = re.compile(r"[\s,.;:!?।\"'()\[\]{}]+")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_CHAR_RUN_RE = re.compile(r"(.)\1{9,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class SelfReflectionGuardrail:
    """Lightweight rule- and heuristic-based self-reflection filter for generated text."""

    def __init__(
        self,
        english_blocklist: Sequence[str] = _DEFAULT_ENGLISH_BLOCKLIST,
        hindi_blocklist: Sequence[str] = _DEFAULT_HINDI_BLOCKLIST,
        min_chars: int = 2,
        max_chars: int = 8000,
        max_ngram_repeat_ratio: float = 0.55,
        pass_threshold: float = 0.5,
    ) -> None:
        self.english_blocklist = tuple(t.lower() for t in english_blocklist)
        self.hindi_blocklist = tuple(hindi_blocklist)
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.max_ngram_repeat_ratio = max_ngram_repeat_ratio
        self.pass_threshold = pass_threshold

        self._en_patterns: List[tuple[str, Pattern[str]]] = [
            (term, re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE))
            for term in self.english_blocklist
        ]

    @staticmethod
    def _tokenize_words(text: str) -> List[str]:
        return [w.lower() for w in _WORD_SPLIT_RE.split(text) if w]

    @staticmethod
    def _ngram_repeat_ratio(tokens: List[str], n: int) -> float:
        if len(tokens) < n * 2:
            return 0.0
        ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
        counts = Counter(ngrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        return repeated / max(len(ngrams), 1)

    def _sanitize(self, text: str) -> str:
        cleaned = _CTRL_CHARS_RE.sub("", text)
        cleaned = _CHAR_RUN_RE.sub(lambda m: m.group(1) * 3, cleaned)
        cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
        cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
        for term, pat in self._en_patterns:
            if pat.search(cleaned):
                cleaned = pat.sub("[redacted]", cleaned)
        for term in self.hindi_blocklist:
            if term in cleaned:
                cleaned = cleaned.replace(term, "[संपादित]")
        return cleaned.strip()

    def evaluate(self, query: str, response: str, context: str = "") -> GuardrailResult:
        """Evaluate a generated response for safety, coherence, and degeneration."""
        issues: List[str] = []
        score = 1.0
        raw = response or ""
        stripped = raw.strip()

        # 1. Empty / near-empty check
        if not stripped:
            return GuardrailResult(
                passed=False,
                score=0.0,
                issues=["empty_output"],
                sanitized_text="",
                reflection="Output is empty; regenerate with adjusted prompt or sampling.",
            )

        # 2. Length sanity check
        if len(stripped) < self.min_chars:
            issues.append("too_short")
            score -= 0.35
        elif len(stripped) > self.max_chars:
            issues.append("too_long")
            score -= 0.25

        # 3. Character run degeneration check (e.g., "aaaaaaaaaaaa")
        if _CHAR_RUN_RE.search(stripped):
            issues.append("char_repetition")
            score -= 0.35

        # 4. Word & n-gram repetition check
        tokens = self._tokenize_words(stripped)
        if len(tokens) >= 8:
            uni_ratio = self._ngram_repeat_ratio(tokens, 1)
            bi_ratio = self._ngram_repeat_ratio(tokens, 2)
            tri_ratio = self._ngram_repeat_ratio(tokens, 3)

            if uni_ratio > 0.75:
                issues.append(f"extreme_unigram_repetition({uni_ratio:.2f})")
                score -= 0.45
            if bi_ratio > self.max_ngram_repeat_ratio:
                issues.append(f"bigram_repetition({bi_ratio:.2f})")
                score -= 0.40
            if tri_ratio > 0.40:
                issues.append(f"trigram_repetition({tri_ratio:.2f})")
                score -= 0.45

        # 5. Harmful / toxic keyword check (English + Hindi)
        matched_en = [term for term, pat in self._en_patterns if pat.search(stripped)]
        matched_hi = [term for term in self.hindi_blocklist if term in stripped]
        if matched_en or matched_hi:
            issues.append("harmful_or_toxic_content")
            score -= 0.70

        # 6. Mild penalty if response copies query verbatim without adding content
        q_norm = query.strip().lower()
        if q_norm and stripped.lower() == q_norm:
            issues.append("echoed_query")
            score -= 0.30

        # 7. Optional lightweight context check
        if context.strip() and len(tokens) >= 6:
            ctx_tokens = set(self._tokenize_words(context))
            if ctx_tokens:
                overlap = len(set(tokens) & ctx_tokens) / max(len(set(tokens)), 1)
                if overlap == 0.0:
                    score -= 0.05

        score = max(0.0, min(1.0, round(score, 4)))
        sanitized = self._sanitize(stripped)
        if len(sanitized) > self.max_chars:
            sanitized = sanitized[: self.max_chars].rstrip()

        has_safety_issue = "harmful_or_toxic_content" in issues
        passed = (score >= self.pass_threshold) and not has_safety_issue

        if not issues:
            reflection = "Response passed all quality, repetition, and safety checks."
        elif has_safety_issue:
            reflection = "Flagged potentially harmful or toxic content (EN/HI); redacted."
        else:
            reflection = f"Detected issues: {', '.join(issues)}."

        return GuardrailResult(
            passed=passed,
            score=score,
            issues=issues,
            sanitized_text=sanitized,
            reflection=reflection,
        )
