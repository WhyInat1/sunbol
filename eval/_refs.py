"""Reference lookups (text lives in the data folder, never in git)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from ._io import read_jsonl

NOISE_LANGS = ("hi", "kn", "ta", "te", "bn", "mr")
FLEURS_LANGS = ("as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sd", "ta", "te", "ur")


@lru_cache(maxsize=64)
def _fleurs(root: str, lang: str) -> Dict[int, Dict[str, Any]]:
    return {int(r["row"]): r for r in read_jsonl(Path(root) / "fleurs" / lang / "meta.jsonl")}


def fleurs_rows(root: Path, lang: str, set_name: str = "") -> List[Dict[str, Any]]:
    rows = sorted(_fleurs(str(root), lang).values(), key=lambda r: int(r["row"]))
    return [r for r in rows if not set_name or r.get("set") == set_name]


def fleurs_row(root: Path, lang: str, row: int) -> Dict[str, Any]:
    return _fleurs(str(root), lang)[int(row)]


def kathbath_rows(root: Path, lang: str) -> List[Dict[str, Any]]:
    return read_jsonl(Path(root) / "kathbath" / lang / "meta.jsonl")


def clear_cache() -> None:
    _fleurs.cache_clear()
