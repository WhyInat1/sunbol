"""Model manager: one cache folder, SHA-256 pinned downloads, no surprises.

* Cache root: ``SUNBOL_HOME`` or the platform cache folder (``~/.cache/sunbol``).
  Layout ``<root>/models/<model_id>/<version>/<file>``; folders are never reused
  across versions.
* Every file is pinned by size and SHA-256 in ``data/models.json``. Downloads go
  to ``.part`` (resumed with HTTP Range), are checked, then renamed. A damaged
  file is deleted and fetched once more, then ``CORRUPT_MODEL`` is raised.
* ``SUNBOL_OFFLINE=1``: never touch the network; a missing model raises ``OFFLINE``.
* Models that are only reachable through a third-party copy of a gated upstream
  repo ("dev mirrors") load only with ``SUNBOL_ALLOW_DEV_MIRRORS=1`` and add the
  ``dev_mirror_model`` warning to every result.
* This module is the only place in Sunbol that opens network connections, and
  only to download model files. Sunbol sends no telemetry and switches off
  onnxruntime's (``ORT_DISABLE_TELEMETRY=1``).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable, Dict, Iterable, List, Optional

from .errors import CorruptModel, InvalidArgument, ModelUnavailable, NotFound, Offline

__all__ = [
    "home",
    "manifest",
    "ModelSpec",
    "spec",
    "model_dir",
    "is_present",
    "is_allowed",
    "dev_mirrors_allowed",
    "offline",
    "ensure",
    "status",
    "DEV_MIRROR_WARNING",
    "set_runtime_env",
]

DEV_MIRROR_WARNING = {
    "code": "dev_mirror_model",
    "message": "an Indian-language model was loaded from a development mirror (SUNBOL_ALLOW_DEV_MIRRORS=1); "
    "for development and testing only",
}

_CONNECT_TIMEOUT = 30
_RETRIES = 3
_CHUNK = 1 << 20


def _truthy(v: Optional[str]) -> bool:
    return (v or "").strip().lower() in ("1", "true", "yes", "on")


def offline() -> bool:
    return _truthy(os.environ.get("SUNBOL_OFFLINE"))


def dev_mirrors_allowed() -> bool:
    return _truthy(os.environ.get("SUNBOL_ALLOW_DEV_MIRRORS"))


def set_runtime_env() -> None:
    """Switch off telemetry and implicit Hub access for libraries we load."""
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    for k, v in (
        ("HF_HUB_DISABLE_TELEMETRY", "1"),
        ("HF_HUB_OFFLINE", "1"),
        ("TRANSFORMERS_OFFLINE", "1"),
        ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1"),
        ("DO_NOT_TRACK", "1"),
    ):
        os.environ.setdefault(k, v)
    try:  # Windows builds of onnxruntime emit ETW telemetry events unless disabled
        import onnxruntime as ort  # type: ignore

        fn = getattr(ort, "disable_telemetry_events", None)
        if fn:
            fn()
    except Exception:
        pass


def home() -> Path:
    env = os.environ.get("SUNBOL_HOME")
    if env:
        return Path(env).expanduser()
    try:
        from platformdirs import user_cache_dir  # type: ignore

        return Path(user_cache_dir("sunbol", appauthor=False))
    except Exception:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        return Path(base) / "sunbol"


# --------------------------------------------------------------------------- manifest


@dataclass(frozen=True)
class FileSpec:
    name: str
    url: str
    size: int
    sha256: str
    member: Optional[str] = None  # path inside a zip/wheel at ``url``
    archive_sha256: Optional[str] = None
    archive_size: Optional[int] = None


@dataclass(frozen=True)
class ModelSpec:
    id: str
    version: str
    licence: str
    purpose: str
    dev_mirror: bool
    upstream: str
    source: str
    files: tuple = field(default_factory=tuple)
    optional_files: tuple = field(default_factory=tuple)

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


_MANIFEST: Optional[Dict[str, ModelSpec]] = None


def _manifest_path() -> Path:
    return Path(__file__).with_name("data") / "models.json"


def _safe_name(name: str) -> str:
    p = PurePosixPath(name)
    if not name or p.is_absolute() or ".." in p.parts or "\\" in name or name.startswith("~") or ":" in name:
        raise CorruptModel(f"unsafe file name in the model manifest: {name!r}")
    return name


def load_manifest(path: Optional[Path] = None) -> Dict[str, ModelSpec]:
    data = json.loads(Path(path or _manifest_path()).read_text("utf-8"))
    out: Dict[str, ModelSpec] = {}
    for mid, m in data["models"].items():
        files = tuple(
            FileSpec(_safe_name(f["name"]), f["url"], int(f["size"]), f["sha256"].lower(), f.get("member"),
                     f.get("archive_sha256"), f.get("archive_size"))
            for f in m["files"]
        )
        out[mid] = ModelSpec(
            id=mid,
            version=_safe_name(m["version"]),
            licence=m["licence"],
            purpose=m.get("purpose", ""),
            dev_mirror=bool(m.get("dev_mirror", False)),
            upstream=m.get("upstream", ""),
            source=m.get("source", ""),
            files=files,
        )
    return out


def manifest() -> Dict[str, ModelSpec]:
    global _MANIFEST
    if _MANIFEST is None:
        _MANIFEST = load_manifest()
    return _MANIFEST


def spec(model_id: str) -> ModelSpec:
    m = manifest()
    if model_id not in m:
        raise NotFound(f"unknown model \"{model_id}\"", hint="run `sunbol models` to list models", param="model")
    return m[model_id]


def model_dir(model_id: str) -> Path:
    s = spec(model_id)
    return home() / "models" / s.id / s.version


def _stamp_text(s: ModelSpec) -> str:
    h = hashlib.sha256()
    for f in s.files:
        h.update(f"{f.name}\0{f.size}\0{f.sha256}\n".encode())
    return h.hexdigest()


def is_present(model_id: str) -> bool:
    """All files there with the right sizes and a matching verification stamp (no hashing, no network)."""
    try:
        s = spec(model_id)
    except NotFound:
        return False
    d = model_dir(model_id)
    stamp = d / ".verified"
    try:
        if stamp.read_text("utf-8").strip() != _stamp_text(s):
            return False
    except OSError:
        return False
    for f in s.files:
        p = d / f.name
        try:
            if p.stat().st_size != f.size:
                return False
        except OSError:
            return False
    return True


def is_allowed(model_id: str) -> bool:
    s = spec(model_id)
    return (not s.dev_mirror) or dev_mirrors_allowed()


def usable(model_id: str) -> bool:
    """Can this model be used right now without breaking a rule (present, or downloadable)?"""
    try:
        if not is_allowed(model_id):
            return False
    except NotFound:
        return False
    if is_present(model_id):
        return True
    return not offline()


def _blocked(s: ModelSpec) -> ModelUnavailable:
    return ModelUnavailable(
        f"{s.purpose or s.id} needs the model \"{s.id}\", which is only available from a development mirror "
        f"of a gated upstream repository ({s.upstream}) in this version",
        hint="this install can transcribe English; for development and testing only, set SUNBOL_ALLOW_DEV_MIRRORS=1",
        param="model",
    )


def ensure(model_id: str, progress: Optional[Callable[[float], None]] = None) -> Path:
    """Return the model folder, downloading and checking it first if needed."""
    s = spec(model_id)
    if s.dev_mirror and not dev_mirrors_allowed():
        raise _blocked(s)
    d = model_dir(model_id)
    if is_present(model_id):
        return d
    if offline():
        raise Offline(
            f"the model \"{s.id}\" is not downloaded and SUNBOL_OFFLINE=1 forbids downloads",
            hint=f"run `sunbol models --download {s.id}` once while online, or unset SUNBOL_OFFLINE",
            param="model",
        )
    d.mkdir(parents=True, exist_ok=True)
    with _file_lock(d / ".lock"):
        if is_present(model_id):
            return d
        total = max(1, s.size)
        done = 0
        for f in s.files:
            target = d / f.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.stat().st_size == f.size and _sha256(target) == f.sha256:
                done += f.size
                if progress:
                    progress(done / total)
                continue
            for attempt in (1, 2):
                if target.exists():
                    target.unlink()
                _fetch_file(f, target, lambda n: progress((done + n) / total) if progress else None)
                if target.stat().st_size == f.size and _sha256(target) == f.sha256:
                    break
                target.unlink()
                if attempt == 2:
                    raise CorruptModel(
                        f"model file {f.name} failed its SHA-256 check twice",
                        hint="the download source may be damaged; try again later or report it",
                        param="model",
                    )
            done += f.size
            if progress:
                progress(done / total)
        (d / ".verified").write_text(_stamp_text(s), "utf-8")
    return d


def verify(model_id: str) -> List[str]:
    """Deep check (hashes every file). Returns the names that fail."""
    s = spec(model_id)
    d = model_dir(model_id)
    bad = []
    for f in s.files:
        p = d / f.name
        if not p.exists() or p.stat().st_size != f.size or _sha256(p) != f.sha256:
            bad.append(f.name)
    return bad


def status() -> List[dict]:
    rows = []
    for mid, s in manifest().items():
        rows.append({
            "id": mid,
            "version": s.version,
            "licence": s.licence,
            "purpose": s.purpose,
            "size_mb": round(s.size / 1e6, 1),
            "downloaded": is_present(mid),
            "dev_mirror": s.dev_mirror,
            "allowed": is_allowed(mid),
            "path": str(model_dir(mid)),
        })
    return rows


# --------------------------------------------------------------------------- download


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(_CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def _base_override(url: str, model_id_and_name: str) -> str:
    base = os.environ.get("SUNBOL_MODEL_BASE_URL")
    if base:
        return base.rstrip("/") + "/" + model_id_and_name
    return url


def _check_url(url: str) -> None:
    if not url.startswith("https://"):
        raise InvalidArgument(f"model URLs must use https: {url}", param="model")


def _fetch_file(f: FileSpec, target: Path, progress: Callable[[int], None]) -> None:
    if f.member:
        _fetch_member(f, target)
        progress(f.size)
        return
    _download(f.url, target, f.size, progress)


def _download(url: str, target: Path, size: int, progress: Callable[[int], None]) -> None:
    _check_url(url)
    part = target.with_name(target.name + ".part")
    last_err: Optional[Exception] = None
    for attempt in range(_RETRIES):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have == size:
            break
        req = urllib.request.Request(url, headers={"User-Agent": "sunbol-model-download"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=_CONNECT_TIMEOUT) as r:
                if have and getattr(r, "status", 200) != 206:
                    have = 0  # server ignored Range: start over
                    mode = "wb"
                else:
                    mode = "ab" if have else "wb"
                with open(part, mode) as out:
                    got = have
                    while True:
                        b = r.read(_CHUNK)
                        if not b:
                            break
                        out.write(b)
                        got += len(b)
                        if got > size:
                            raise CorruptModel(f"download of {target.name} is larger than expected", param="model")
                        progress(got)
            if part.stat().st_size == size:
                break
        except CorruptModel:
            part.unlink(missing_ok=True)
            raise
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            last_err = e
            time.sleep(min(8, 2 ** attempt))
    else:
        raise ModelUnavailable(
            f"could not download {target.name}: {type(last_err).__name__ if last_err else 'incomplete'}",
            hint="check the internet connection and try again (downloads resume)",
            param="model",
        )
    os.replace(part, target)


def _fetch_member(f: FileSpec, target: Path) -> None:
    """Download an archive (zip/wheel), check its hash, extract one member, never execute anything."""
    tmpdir = Path(tempfile.mkdtemp(prefix="sunbol-dl-", dir=str(target.parent)))
    try:
        arch = tmpdir / "archive"
        _download(f.url, arch, int(f.archive_size or 0) or _remote_size(f.url), lambda n: None)
        if f.archive_sha256 and _sha256(arch) != f.archive_sha256:
            raise CorruptModel(f"archive for {f.name} failed its SHA-256 check", param="model")
        with zipfile.ZipFile(arch) as z:
            member = _safe_name(f.member or "")
            with z.open(member) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "sunbol-model-download"})
    with urllib.request.urlopen(req, timeout=_CONNECT_TIMEOUT) as r:
        return int(r.headers.get("Content-Length", "0"))


@contextlib.contextmanager
def _file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        if sys.platform == "win32":  # pragma: no cover
            import msvcrt

            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.5)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            if sys.platform != "win32":
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()
