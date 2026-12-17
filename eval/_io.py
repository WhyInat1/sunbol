"""Shared file helpers for the eval harness: paths, hashes, WAV, manifests, results.

Only the standard library and numpy are used, so the harness runs without
extra installs. Audio decoding of non-WAV formats (m4a, flac) uses the
ffmpeg command-line tool when it is present.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

import numpy as np

SR = 16000
REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = Path(__file__).resolve().parent / "data"
MIN_FREE_BYTES = 3 * 1024 ** 3  # v0.1 spec §1: keep >= 3 GB free


# ---------------------------------------------------------------- paths
def data_dir(override: Optional[str] = None) -> Path:
    """Where downloaded and generated audio lives (never inside git)."""
    if override:
        p = Path(override)
    elif os.environ.get("SUNBOL_DATA"):
        p = Path(os.environ["SUNBOL_DATA"])
    else:
        p = REPO_ROOT.parent / "sunbol-data"
    p = p.resolve()
    if _inside(p, REPO_ROOT):
        raise SystemExit(f"refusing to keep eval data inside the repository: {p}")
    return p


def _inside(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def free_bytes(path: Path) -> int:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def check_disk(path: Path, need: int = 0, floor: int = MIN_FREE_BYTES) -> None:
    """Stop before a write would leave less than `floor` bytes free."""
    free = free_bytes(path)
    if free - need < floor:
        raise DiskLow(f"only {free / 1e9:.2f} GB free at {path}; need {need / 1e9:.2f} GB "
                      f"and must keep {floor / 1e9:.1f} GB free")


class DiskLow(RuntimeError):
    pass


# ---------------------------------------------------------------- hashing / atomic write
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


# ---------------------------------------------------------------- WAV
def wav_bytes(x: np.ndarray, sr: int = SR) -> bytes:
    """float32 [-1, 1] mono -> 16-bit PCM WAV bytes (deterministic)."""
    import io

    x = np.asarray(x, dtype=np.float64)
    pcm = np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def write_wav(path: Path, x: np.ndarray, sr: int = SR) -> str:
    """Write atomically; return the sha256 of the written bytes."""
    b = wav_bytes(x, sr)
    atomic_write_bytes(path, b)
    return sha256_bytes(b)


def read_wav(path: Path) -> tuple:
    """Return (float32 mono samples, sample rate). PCM 8/16/24/32-bit or IEEE float; first channel."""
    with open(path, "rb") as f:
        return read_wav_bytes(f.read())


def read_wav_bytes(b: bytes) -> tuple:
    """Parse a RIFF/WAVE file (PCM, IEEE float or WAVE_FORMAT_EXTENSIBLE)."""
    import struct

    if len(b) < 12 or b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise WavError("not a RIFF/WAVE file")
    p, fmt, data = 12, None, None
    while p + 8 <= len(b):
        cid, size = b[p:p + 4], struct.unpack("<I", b[p + 4:p + 8])[0]
        body = b[p + 8:p + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            data = body
            break
        p += 8 + size + (size & 1)
    if fmt is None or data is None or len(fmt) < 16:
        raise WavError("missing fmt or data chunk")
    tag, n_ch, sr, _br, _ba, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == 0xFFFE and len(fmt) >= 26:
        tag = struct.unpack("<H", fmt[24:26])[0]
    width = bits // 8
    usable = len(data) - len(data) % (width * n_ch) if width and n_ch else 0
    data = data[:usable]
    if tag == 3:
        dt = "<f4" if width == 4 else "<f8"
        a = np.frombuffer(data, dtype=dt).astype(np.float32)
        if n_ch > 1:
            a = a.reshape(-1, n_ch)[:, 0]
        return np.ascontiguousarray(a), sr
    if tag != 1:
        raise WavError(f"unsupported WAV format tag {tag}")
    return _pcm_to_float(data, width, n_ch), sr


class WavError(ValueError):
    pass


def _pcm_to_float(raw: bytes, width: int, n_ch: int) -> np.ndarray:
    if width == 1:
        a = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        a = v.astype(np.float32) / float(1 << 23)
    elif width == 4:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"unsupported sample width {width}")
    if n_ch > 1:
        a = a.reshape(-1, n_ch)[:, 0]
    return np.ascontiguousarray(a, dtype=np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(np.asarray(x, dtype=np.float64), sr_out // g, sr_in // g).astype(np.float32)


def load_audio(path: Path, sr: int = SR) -> np.ndarray:
    """Load any audio file as float32 mono at `sr` (WAV natively, others via ffmpeg)."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        try:
            x, s = read_wav(path)
            return resample(x, s, sr)
        except WavError:
            pass
    return ffmpeg_decode(path, sr)


def ffmpeg_decode(path: Path, sr: int = SR) -> np.ndarray:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg is needed to decode " + str(path))
    out = subprocess.run(
        [exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
         "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    return np.frombuffer(out, dtype="<i2").astype(np.float32) / 32768.0


def ffmpeg_decode_bytes(data: bytes, sr: int = SR, suffix: str = ".bin") -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=suffix) as t:
        t.write(data)
        t.flush()
        return ffmpeg_decode(Path(t.name), sr)


# ---------------------------------------------------------------- manifests
class Manifest:
    """A sha256-pinned list of files, stored as JSON in eval/data/.

    The first fetch records each file's hash (trust on first use); every later
    fetch must match the pinned hash, or the file is rejected and re-fetched.
    Paths are relative to the data folder.
    """

    def __init__(self, path: Path, name: str, **meta: Any):
        self.path = Path(path)
        doc = read_json(self.path, None)
        if doc is None:
            doc = {"schema": 1, "name": name, "files": {}}
            doc.update(meta)
            self.created = True
        else:
            self.created = False
            for k, v in meta.items():
                doc.setdefault(k, v)
        self.doc = doc

    @property
    def files(self) -> Dict[str, Dict[str, Any]]:
        return self.doc.setdefault("files", {})

    def pinned(self, rel: str) -> Optional[str]:
        e = self.files.get(rel)
        return e.get("sha256") if e else None

    def check_bytes(self, rel: str, data: bytes) -> bool:
        """True if `data` matches the pin, or there is no pin yet."""
        pin = self.pinned(rel)
        return pin is None or pin == sha256_bytes(data)

    def record(self, rel: str, sha: str, size: int, **info: Any) -> None:
        pin = self.pinned(rel)
        if pin is not None and pin != sha:
            raise HashMismatch(f"{rel}: pinned {pin[:12]}..., got {sha[:12]}...")
        e = dict(self.files.get(rel, {}))
        e.update(info)
        e["sha256"] = sha
        e["bytes"] = int(size)
        self.files[rel] = e

    def verify_file(self, root: Path, rel: str) -> bool:
        p = Path(root) / rel
        pin = self.pinned(rel)
        if pin is None or not p.is_file():
            return False
        return sha256_file(p) == pin

    def verify_all(self, root: Path) -> Dict[str, List[str]]:
        bad, missing, ok = [], [], []
        for rel, e in sorted(self.files.items()):
            p = Path(root) / rel
            if not p.is_file():
                missing.append(rel)
            elif sha256_file(p) != e.get("sha256"):
                bad.append(rel)
            else:
                ok.append(rel)
        return {"ok": ok, "bad": bad, "missing": missing}

    def total_bytes(self) -> int:
        return sum(int(e.get("bytes", 0)) for e in self.files.values())

    def save(self) -> None:
        self.doc["n_files"] = len(self.files)
        self.doc["total_bytes"] = self.total_bytes()
        write_json(self.path, self.doc)


class HashMismatch(RuntimeError):
    pass


def store_verified(m: Manifest, root: Path, rel: str, data: bytes, **info: Any) -> bool:
    """Write `data` at root/rel if it matches the pin (or pin it). Returns False on mismatch."""
    sha = sha256_bytes(data)
    pin = m.pinned(rel)
    if pin is not None and pin != sha:
        log(f"HASH MISMATCH {rel}: pinned {pin[:12]} got {sha[:12]}; not stored")
        return False
    check_disk(root, len(data))
    atomic_write_bytes(Path(root) / rel, data)
    m.record(rel, sha, len(data), **info)
    return True


# ---------------------------------------------------------------- results (resumable JSONL)
class Results:
    """Append-only JSONL with one record per decode, keyed by `key`.

    A run that is killed part-way leaves at most one broken last line; it is
    ignored on load, and the run resumes from the first key not yet done.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.records: Dict[str, Dict[str, Any]] = {}
        self.broken_lines = 0
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        with open(self.path, "rb") as f:
            data = f.read()
        lines = data.split(b"\n")
        good: List[bytes] = []
        for ln in lines:
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln.decode("utf-8"))
                self.records[rec["key"]] = rec
                good.append(ln)
            except (ValueError, KeyError, UnicodeDecodeError):
                self.broken_lines += 1
        if self.broken_lines:
            # rewrite without the broken line so later appends stay parseable
            atomic_write_bytes(self.path, b"".join(g + b"\n" for g in good))

    def done(self, key: str) -> bool:
        return key in self.records

    def add(self, rec: Dict[str, Any]) -> None:
        if "key" not in rec:
            raise ValueError("record needs a key")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.records[rec["key"]] = rec

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return iter(self.records.values())

    def __len__(self) -> int:
        return len(self.records)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out = []
    if not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
    return out


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    atomic_write_text(path, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows))


def stable_seed(*parts: Any) -> int:
    """Deterministic 63-bit seed from any printable parts (no Python hash randomisation)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") >> 1
