"""Text chunking and frame-span allocation.

Space-delimited text is cut into groups of ``words_per_chunk`` words (chunks
shorter than two words merge into a neighbour). Unspaced CJK text is cut at
CJK punctuation and sliced to ~``2 * words_per_chunk`` characters. Chunks get
contiguous frame spans that tile the canvas exactly, proportional to their
number of spoken characters.
"""
from __future__ import annotations

import re
from typing import List, Sequence, Tuple

MIN_WORDS = 2
_CJK_RE = re.compile("[぀-ヿ㐀-䶿一-鿿"
                     "豈-﫿ｦ-ﾟ]")
_CJK_PUNCT_SPLIT = re.compile(r"(?<=[。！？；：，、．])")


def countable_chars(text: str) -> int:
    """Characters that take speaking time (no spaces, no punctuation)."""
    return sum(1 for ch in text if not ch.isspace() and ch not in ".,!?;:…\"'()[]")


def is_cjk_text(text: str) -> bool:
    ns = [c for c in text if not c.isspace()]
    return bool(ns) and sum(bool(_CJK_RE.match(c)) for c in ns) / len(ns) > 0.3


def _merge_short(units: List[str], min_words: int = MIN_WORDS) -> List[str]:
    """Merge any unit with fewer than ``min_words`` words into its previous
    neighbour (or the next one for the first unit)."""
    units = [u for u in units if u.strip()]
    changed = True
    while changed and len(units) > 1:
        changed = False
        for i, u in enumerate(units):
            if len(u.split()) >= min_words:
                continue
            if i > 0:
                units[i - 1] = (units[i - 1] + " " + u).strip()
            else:
                units[i + 1] = (u + " " + units[i + 1]).strip()
            units.pop(i)
            changed = True
            break
    return units


def _cjk_chunks(text: str, group_chars: int, min_chars: int) -> List[str]:
    pieces = [p for p in _CJK_PUNCT_SPLIT.split(text) if p]
    out: List[str] = []
    for p in pieces:
        if len(p) > 2 * group_chars:
            out.extend(p[i:i + group_chars] for i in range(0, len(p), group_chars))
        else:
            out.append(p)
    merged: List[str] = []
    for p in out:
        if merged and (len(p.strip()) < min_chars or len(merged[-1].strip()) < min_chars):
            merged[-1] += p
        else:
            merged.append(p)
    assert "".join(merged) == text
    return merged


def chunk_text(text: str, words_per_chunk: int = 4, whole: bool = False) -> List[str]:
    """Split ``text`` into chunk strings (``whole`` -> one chunk).

    CJK text always uses the character chunker (also with ``whole``), exactly
    as in the experiments behind the samples page."""
    if is_cjk_text(text):
        gs = int(words_per_chunk)
        return _cjk_chunks(text, max(2, 2 * gs), max(1, gs))
    if whole:
        return [text]
    words = text.split()
    g = max(1, int(words_per_chunk))
    units = _merge_short([" ".join(words[i:i + g]) for i in range(0, len(words), g)])
    return units or [text]


def allocate_spans(chunks: Sequence[str], total_frames: int) -> List[Tuple[int, int]]:
    """Exact partition of ``[0, total_frames)`` into contiguous per-chunk
    spans (>= 1 frame each), proportional to countable characters."""
    n = len(chunks)
    if n == 0:
        return []
    total = int(total_frames)
    if total < n:
        raise ValueError(f"{total} frames cannot hold {n} chunks")
    weights = [max(1, countable_chars(c)) for c in chunks]
    tw = float(sum(weights))
    bounds, cum = [0], 0
    for w in weights:
        cum += w
        bounds.append(int(round(total * cum / tw)))
    for i in range(1, n + 1):
        bounds[i] = max(bounds[i], bounds[i - 1] + 1)
    bounds[n] = total
    for i in range(n - 1, 0, -1):
        bounds[i] = min(bounds[i], bounds[i + 1] - 1)
    return [(bounds[i], bounds[i + 1]) for i in range(n)]
