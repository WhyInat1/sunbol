"""Small pieces shared by the fetch_*.py scripts."""
from __future__ import annotations

import argparse
import posixpath
import tarfile
from pathlib import Path
from typing import Callable, Dict, Iterator, Tuple

from ._io import data_dir, free_bytes, log


def safe_member(name: str) -> bool:
    """Reject absolute names, drive letters, backslashes and any '..' part."""
    if not name or name.startswith(("/", "\\")) or "\\" in name or (len(name) > 1 and name[1] == ":"):
        return False
    parts = posixpath.normpath(name).split("/")
    return ".." not in parts and not posixpath.isabs(name)


def safe_basename(name: str) -> str:
    base = posixpath.basename(name)
    if not base or base in (".", "..") or "/" in base or "\\" in base:
        raise ValueError(f"unsafe member name {name!r}")
    return base


def read_tar_members(path: Path, want: Callable[[str], bool]) -> Iterator[Tuple[str, bytes]]:
    """Yield (name, bytes) of wanted regular files from a local tar (any compression).

    Nothing is extracted to disk by tarfile itself: callers write the bytes
    under names they build, so a hostile archive cannot place files anywhere.
    """
    with tarfile.open(path, "r:*") as tf:
        for m in tf:
            if not m.isfile() or not safe_member(m.name) or not want(m.name):
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            data = f.read()
            if len(data) != m.size:
                raise IOError(f"short read for {m.name}")
            yield m.name, data


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--data-dir", help="data folder (default $SUNBOL_DATA or ../sunbol-data)")
    p.add_argument("--manifest", help="manifest path (default eval/data/<name>.json)")
    p.add_argument("--verify-only", action="store_true", help="only check files on disk against the manifest")
    p.add_argument("--dry-run", action="store_true", help="show what would be fetched, download nothing")
    return p


def report_sizes(root: Path, what: Dict[str, int]) -> None:
    total = sum(what.values())
    log(f"stored {total / 1e6:.1f} MB under {root} ({', '.join(f'{k}: {v / 1e6:.1f} MB' for k, v in what.items())}); "
        f"{free_bytes(root) / 1e9:.1f} GB free")


def resolve_root(args) -> Path:
    root = data_dir(args.data_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root
