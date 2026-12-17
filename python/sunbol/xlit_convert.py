"""Convert the IndicXlit fairseq checkpoint into a plain numpy archive, safely.

The checkpoint is a PyTorch zip whose ``data.pkl`` is a pickle. Pickles can run
code, so this module never uses ``pickle.load``/``torch.load`` on it as-is. A
restricted unpickler resolves only five names (tensor rebuild, Float/Double
storages, OrderedDict, argparse.Namespace); any other global becomes an inert
stub object that never runs. Storages are read as raw little-endian bytes with
numpy. Only the model weights and the architecture arguments are kept.

The converted archive is a file Sunbol makes, not one models.json pins, so
``convert`` also writes a sidecar (``<archive>.sha256``: its sha256 and the
converter format). ``is_verified`` checks both before every load; a missing or
mismatched sidecar means the archive is deleted and converted again.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import pickle
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

__all__ = ["load_checkpoint", "convert", "is_verified", "discard", "sidecar_path", "CONVERTED_NAME",
           "CONVERTER_FORMAT"]

CONVERTED_NAME = "indicxlit-indic-en.npz"
CONVERTER_FORMAT = 1  # bump when the archive layout changes; older archives are then converted again

_DTYPES = {"FloatStorage": "<f4", "DoubleStorage": "<f8", "HalfStorage": "<f2", "LongStorage": "<i8",
           "IntStorage": "<i4", "BoolStorage": "?"}


class _InertStub:
    """Stands in for any global the allow-list does not name. Holds data, runs nothing."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args

    def __setstate__(self, state: Any) -> None:
        self.state = state


class _StorageType:
    def __init__(self, name: str) -> None:
        self.name = name


def _rebuild_tensor_v2(storage, offset, size, stride, *rest):
    arr = storage
    if not size:
        return arr[offset].copy() if arr.size else np.zeros((), arr.dtype)
    itemsize = arr.dtype.itemsize
    return np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size),
                                           strides=tuple(s * itemsize for s in stride)).copy()


class _Restricted(pickle.Unpickler):
    def __init__(self, f, zf: zipfile.ZipFile, prefix: str) -> None:
        super().__init__(f)
        self.zf = zf
        self.prefix = prefix
        self.stubbed: list = []

    def find_class(self, module: str, name: str):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor_v2
        if module == "torch" and name in _DTYPES:
            return _StorageType(name)
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("argparse", "Namespace"):
            return argparse.Namespace
        self.stubbed.append(f"{module}.{name}")
        return _InertStub

    def persistent_load(self, pid):
        kind, stype, key, _loc, numel = pid[:5]
        if kind != "storage" or not isinstance(stype, _StorageType):
            raise pickle.UnpicklingError("unexpected persistent id")
        raw = self.zf.read(f"{self.prefix}/data/{key}")
        return np.frombuffer(raw, dtype=_DTYPES[stype.name])[: int(numel)]


def load_checkpoint(path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], list]:
    with zipfile.ZipFile(path) as zf:
        pkl = next(n for n in zf.namelist() if n.endswith("/data.pkl"))
        prefix = pkl.rsplit("/", 1)[0]
        up = _Restricted(io.BytesIO(zf.read(pkl)), zf, prefix)
        obj = up.load()
    model = obj["model"]
    args = obj.get("args")
    argd = vars(args) if isinstance(args, argparse.Namespace) else {}
    weights = {k: np.asarray(v, dtype=np.float32) for k, v in model.items() if isinstance(v, np.ndarray)}
    keep = {k: v for k, v in argd.items() if isinstance(v, (int, float, str, bool, type(None)))}
    return weights, keep, up.stubbed


def _read_dict(path: Path) -> list:
    syms = []
    for line in Path(path).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        sym = line.rsplit(" ", 1)[0]
        syms.append(sym)
    return syms


def sidecar_path(out_path: Path) -> Path:
    return Path(str(out_path) + ".sha256")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def is_verified(out_path: Path) -> bool:
    """True only if the archive and its sidecar exist, the converter format is current and the sha256 matches."""
    out_path, side = Path(out_path), sidecar_path(out_path)
    try:
        info = json.loads(side.read_text("utf-8"))
        return (isinstance(info, dict) and info.get("format") == CONVERTER_FORMAT
                and info.get("file") == out_path.name and isinstance(info.get("sha256"), str)
                and out_path.is_file() and _sha256(out_path) == info["sha256"])
    except (OSError, ValueError):
        return False


def discard(out_path: Path) -> None:
    """Delete the archive and its sidecar (before converting again)."""
    for p in (Path(out_path), sidecar_path(out_path), Path(str(out_path) + ".part.npz")):
        try:
            p.unlink()
        except FileNotFoundError:
            pass


def convert(source_dir: Path, out_path: Path) -> str:
    """source_dir = .../indicxlit-indic-en-v1.0. Writes out_path (.npz) and its sha256 sidecar. Returns the sha256."""
    source_dir = Path(source_dir)
    weights, args, stubbed = load_checkpoint(source_dir / "transformer" / "indicxlit.pt")
    src_syms = _read_dict(source_dir / "corpus-bin" / "dict.hi.txt")  # joint Indic source dictionary
    tgt_syms = _read_dict(source_dir / "corpus-bin" / "dict.en.txt")
    meta = {"args": args, "src_symbols": src_syms, "tgt_symbols": tgt_syms, "stubbed_globals": stubbed,
            "format": CONVERTER_FORMAT}
    tmp = Path(str(out_path) + ".part.npz")
    np.savez(tmp, __meta__=np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8),
             **{k.replace(".", "__"): v for k, v in weights.items()})
    h = _sha256(tmp)
    side = sidecar_path(out_path)
    side_tmp = Path(str(side) + ".part")
    side_tmp.write_text(json.dumps({"file": Path(out_path).name, "sha256": h, "format": CONVERTER_FORMAT}) + "\n",
                        "utf-8")
    tmp.replace(out_path)
    side_tmp.replace(side)  # written last: an archive without a sidecar is never trusted
    return h
