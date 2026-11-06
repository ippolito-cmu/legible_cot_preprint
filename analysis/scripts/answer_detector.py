"""
answer_detector.py: Regex detector for where the gold answer first appears in a trace, used by the leakage analyses.
For multiple-choice datasets the answer letter must be an uppercase standalone letter, so the article "a" does not
match gold option A; surrounding words are matched case-insensitively. The position is the end of the earliest match.
MATH and Connections use lib/detect_early_answers.py unchanged.
"""

import os
import re
import sys
from typing import List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lib')))
import detect_early_answers as _orig  # noqa: E402


def _patterns_mc(gt: str) -> List[str]:
    """Conclusory patterns for an MC letter; the letter itself must be uppercase and standalone."""
    g = rf"(?-i:(?<![A-Za-z]){re.escape(gt.upper())}(?![A-Za-z]))"
    return [
        rf"\\boxed\{{{g}\}}",
        rf"(?:the\s+)?(?:correct\s+)?(?:answer|choice|option)(?:\s+is|\s+would\s+be|\s+must\s+be|\s+should\s+be)\s+(?:likely\s+)?(?:option\s+|choice\s+)?\(?{g}\)?",
        rf"answer[:\s]+\(?{g}\)?(?:\s|$|\.)",
        rf"(?:so|hence|therefore)[,.]\s+.{{0,80}}?\bis\s+(?:option\s+)?\(?{g}\)?(?:\s|$|[.!,])",
        rf"(?:so|hence|therefore)[,.]?\s+(?:the\s+)?(?:correct\s+)?(?:answer\s+(?:is|must\s+be)\s+)?\(?{g}\)?(?:\s|$|[.!,])",
        rf"(?:option\s+)?\(?{g}\)?\s+is\s+(?:the\s+)?correct",
        rf"\*\*\(?{g}\)?\*\*",
        rf"final\s+answer[:\s]+\(?{g}\)?",
        rf"(?:the\s+)?correct\s+(?:choice|option)\s+(?:is|would\s+be)\s+\(?{g}\)?",
        rf"(?:answer|choice|option|result|conclusion)\s+(?:is\s+)?(?:option\s+)?\(?{g}\)?[.\s]",
    ]


def _first_letter_end(text: str, patterns: List[str]) -> Optional[int]:
    """Earliest end offset over all pattern matches, i.e. where the answer letter is stated."""
    best = None
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m is not None and (best is None or m.end() < best):
            best = m.end()
    return best


def first_appearance_pct(trace_text: str, ground_truth: str, dataset: str) -> Optional[float]:
    """Fraction of the trace (chars) before the gold answer first appears in a conclusory context (None = not found)."""
    if not trace_text or not ground_truth:
        return None
    gt = ground_truth.strip()
    if dataset in ('gpqa', 'lsat') and len(gt) == 1 and gt.isalpha():
        idx = _first_letter_end(trace_text, _patterns_mc(gt))
        return idx / len(trace_text) if idx is not None else None
    return _orig._first_appearance_pct(trace_text, ground_truth, dataset)
