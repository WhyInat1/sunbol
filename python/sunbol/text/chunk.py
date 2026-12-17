"""Split text for speech: sentences at । ॥ . ! ? … (word-final only), then clauses, then words."""

from __future__ import annotations

import re
from typing import List

__all__ = ["sentences", "chunks"]

_SENT_END = re.compile(r"(?<=[।॥!?…])\s+|(?<=[^\s.\d][.])\s+(?=\S)")
_CLAUSE = re.compile(r"(?<=[,;:—])\s+|\s+(?=(?:और|लेकिन|पर|मगर|क्योंकि|ಮತ್ತು|ಆದರೆ|மற்றும்|ஆனால்|మరియు|కానీ|and|but|because)\s)")


def sentences(text: str) -> List[str]:
    t = re.sub(r"\s+", " ", text or "").strip()
    if not t:
        return []
    parts = [p.strip() for p in _SENT_END.split(t)]
    return [p for p in parts if p]


def chunks(text: str, max_chars: int = 240) -> List[str]:
    """Sentences no longer than ``max_chars``; long ones split at clauses, then at words."""
    out: List[str] = []
    for s in sentences(text):
        if len(s) <= max_chars:
            out.append(s)
            continue
        cur = ""
        for clause in _CLAUSE.split(s):
            clause = clause.strip()
            if not clause:
                continue
            if len(clause) > max_chars:
                for w in clause.split(" "):
                    if cur and len(cur) + 1 + len(w) > max_chars:
                        out.append(cur)
                        cur = w
                    else:
                        cur = (cur + " " + w).strip()
                continue
            if cur and len(cur) + 1 + len(clause) > max_chars:
                out.append(cur)
                cur = clause
            else:
                cur = (cur + " " + clause).strip()
        if cur:
            out.append(cur)
    return out
