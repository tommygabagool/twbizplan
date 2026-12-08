"""Small text helpers shared by TTS, alignment and captions."""

from __future__ import annotations

import re

_SENT_END = re.compile(r"(?<=[.!?…])[\"”’')\]]*\s+(?=[\"“‘(\[]*[A-Z0-9])")

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
         "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def split_sentences(text: str) -> list[str]:
    """Split narration into sentences (keeps punctuation)."""
    text = re.sub(r"\s+", " ", text.strip())
    return [s.strip() for s in _SENT_END.split(text) if s.strip()]


def words(text: str) -> list[str]:
    """Display tokens: whitespace-separated words with their punctuation."""
    return [w for w in re.split(r"\s+", text.strip()) if w]


def _int_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + _int_words(rest))
    if n < 1_000_000:
        rest = n % 1000
        return _int_words(n // 1000) + " thousand" + ("" if rest == 0 else " " + _int_words(rest))
    return str(n)


def number_words(token: str) -> str:
    """'100' -> 'one hundred', '1,000' -> 'one thousand'. Other tokens unchanged."""
    t = token.replace(",", "")
    return _int_words(int(t)) if t.isdigit() and len(t) <= 6 else token


def norm(token: str) -> str:
    """Normalize a word for matching ASR output against the script."""
    t = token.lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"[^a-z0-9']+", "", t)
    t = t.strip("'")
    if t.endswith("'s"):
        t = t[:-2]
    return t


def norm_tokens(text: str) -> list[str]:
    """Normalize free text (e.g. ASR output) into comparable tokens, spelling out numbers."""
    out: list[str] = []
    for w in words(text):
        w2 = number_words(re.sub(r"[^\d,]", "", w)) if re.fullmatch(r"[\d,]+[.,!?;:]*", w) else w
        out += [norm(x) for x in w2.split() if norm(x)]
    return out


def is_sentence_end(word: str) -> bool:
    return bool(re.search(r"[.!?…][\"”’')\]]*$", word))


def is_clause_end(word: str) -> bool:
    return bool(re.search(r"[,;:—–-][\"”’')\]]*$", word)) or is_sentence_end(word)
