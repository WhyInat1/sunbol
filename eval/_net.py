"""Network helpers for the fetchers: resumable downloads, HTTP range reads,
reading single members out of remote ZIP archives (including split ZIPs),
and walking uncompressed tar archives over HTTP with resume.

Standard library only (urllib honours HTTPS_PROXY and SSL_CERT_FILE).
No whole-transfer timeout: only a per-read socket timeout, plus retries
with back-off. Every partial file ends in `.part` and is resumed with a
Range request; a finished file is renamed into place atomically.
"""
from __future__ import annotations

import hashlib
import io
import os
import struct
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from ._io import check_disk, log

USER_AGENT = "sunbol-eval/0.1 (+research evaluation fetcher)"
READ_TIMEOUT = 60
CHUNK = 1 << 20


class FetchError(RuntimeError):
    pass


def _request(url: str, start: Optional[int] = None, end: Optional[int] = None, method: str = "GET"):
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-" + ("" if end is None else str(end))
    req = urllib.request.Request(url, headers=headers, method=method)
    return urllib.request.urlopen(req, timeout=READ_TIMEOUT)


def retry(fn: Callable, what: str, tries: int = 6, base: float = 2.0, sleep=None):
    last = None
    for i in range(tries):
        try:
            return fn()
        except (urllib.error.URLError, OSError, FetchError, EOFError, zlib.error) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 410):
                raise FetchError(f"{what}: HTTP {e.code}") from e
            last = e
            wait = min(60.0, base * (2 ** i))
            log(f"retry {i + 1}/{tries} for {what} after {type(e).__name__}: {e}; waiting {wait:.0f}s")
            (sleep or time.sleep)(wait)
    raise FetchError(f"{what}: gave up after {tries} tries: {last}")


def remote_size(url: str) -> int:
    def go():
        with _request(url, 0, 0) as r:
            cr = r.headers.get("Content-Range")
            if r.status == 206 and cr and "/" in cr:
                return int(cr.rsplit("/", 1)[1])
            cl = r.headers.get("Content-Length")
            if cl is None:
                raise FetchError(f"no size for {url}")
            return int(cl)
    return retry(go, f"size of {url}")


def fetch_bytes(url: str, max_bytes: int = 64 << 20) -> bytes:
    """Small whole-file GET (metadata files)."""
    def go():
        with _request(url) as r:
            data = r.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise FetchError(f"{url} larger than {max_bytes} bytes")
        return data
    return retry(go, url)


def download(url: str, dest: Path, *, sha256: Optional[str] = None, md5: Optional[str] = None,
             size: Optional[int] = None, tries: int = 6) -> Tuple[str, int]:
    """Resumable download to `dest` (via dest.part). Returns (sha256, bytes).

    If the server ignores Range, the partial file is restarted. A size or
    hash mismatch deletes the partial file and raises.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if size:
        have = part.stat().st_size if part.exists() else 0
        check_disk(dest.parent, max(0, size - have))

    def go():
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have == size:
            return
        with _request(url, have if have else None) as r:
            if have and r.status != 206:
                log(f"server ignored Range for {url}; restarting")
                mode = "wb"
            else:
                mode = "ab" if have else "wb"
            with open(part, mode) as f:
                while True:
                    b = r.read(CHUNK)
                    if not b:
                        break
                    f.write(b)
                f.flush()
                os.fsync(f.fileno())
        got = part.stat().st_size
        if size is not None and got < size:
            raise FetchError(f"short read {got} of {size}")

    retry(go, f"download {url}", tries=tries)
    got = part.stat().st_size
    if size is not None and got != size:
        part.unlink()
        raise FetchError(f"{url}: size {got} != expected {size}")
    h_sha, h_md5 = hashlib.sha256(), hashlib.md5()
    with open(part, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h_sha.update(b)
            h_md5.update(b)
    if sha256 and h_sha.hexdigest() != sha256:
        part.unlink()
        raise FetchError(f"{url}: sha256 mismatch")
    if md5 and h_md5.hexdigest() != md5:
        part.unlink()
        raise FetchError(f"{url}: md5 mismatch")
    os.replace(part, dest)
    return h_sha.hexdigest(), got


def download_mirrors(urls, dest: Path, **kw) -> Tuple[str, int]:
    """Try each mirror in turn; a partial file from one mirror is resumed from the next.
    Hash/size checks (kw) are what make the mirrors interchangeable."""
    last: Optional[Exception] = None
    for u in urls:
        try:
            return download(u, dest, tries=3, **kw)
        except FetchError as e:
            last = e
            log(f"mirror failed: {u}: {e}")
    raise FetchError(f"all mirrors failed for {Path(dest).name}: {last}")


# ---------------------------------------------------------------- random access sources
class RangeSource:
    """Byte-range reads from one URL (or any `reader(offset, n) -> bytes`)."""

    def __init__(self, url: str = "", size: Optional[int] = None,
                 reader: Optional[Callable[[int, int], bytes]] = None):
        self.url = url
        self._reader = reader
        self.size = size if size is not None else remote_size(url)
        self.requests = 0

    def read(self, offset: int, n: int) -> bytes:
        if n <= 0:
            return b""
        if offset < 0 or offset + n > self.size:
            raise ValueError(f"range {offset}+{n} outside 0..{self.size}")
        self.requests += 1
        if self._reader is not None:
            return self._reader(offset, n)

        def go():
            with _request(self.url, offset, offset + n - 1) as r:
                if r.status != 206:
                    raise FetchError(f"{self.url}: server did not honour Range (status {r.status})")
                data = r.read(n + 1)
            if len(data) != n:
                raise FetchError(f"{self.url}: got {len(data)} of {n} bytes")
            return data
        return retry(go, f"range {offset}+{n} of {self.url}")


class MultiPartSource:
    """Several RangeSources viewed as one concatenated byte stream (split ZIPs)."""

    def __init__(self, parts: Sequence[RangeSource]):
        self.parts = list(parts)
        self.starts = []
        pos = 0
        for p in self.parts:
            self.starts.append(pos)
            pos += p.size
        self.size = pos

    def disk_offset(self, disk: int, offset: int) -> int:
        return self.starts[disk] + offset

    def read(self, offset: int, n: int) -> bytes:
        out = bytearray()
        while n > 0:
            i = max(k for k, s in enumerate(self.starts) if s <= offset)
            p = self.parts[i]
            local = offset - self.starts[i]
            take = min(n, p.size - local)
            out += p.read(local, take)
            offset += take
            n -= take
        return bytes(out)


# ---------------------------------------------------------------- remote ZIP
@dataclass
class ZipEntry:
    name: str
    method: int
    crc: int
    comp_size: int
    size: int
    disk: int
    local_offset: int


class RemoteZip:
    """Read the central directory of a (possibly split, possibly ZIP64) ZIP
    through range reads, then pull single members without the whole archive."""

    def __init__(self, src):
        self.src = src
        self.multi = isinstance(src, MultiPartSource)
        self.entries: Dict[str, ZipEntry] = {}
        self._read_directory()

    def _abs(self, disk: int, off: int) -> int:
        return self.src.disk_offset(disk, off) if self.multi else off

    def _read_directory(self) -> None:
        size = self.src.size
        tail_n = min(size, 65536 + 22 + 20)
        tail_off = size - tail_n
        tail = self.src.read(tail_off, tail_n)
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise FetchError("not a ZIP archive (no end-of-central-directory record)")
        (_, disk_no, cd_disk, n_disk, n_total, cd_size, cd_off, _clen) = struct.unpack(
            "<IHHHHIIH", tail[i:i + 22])
        last_disk = disk_no
        if 0xFFFF in (disk_no, cd_disk, n_total) or 0xFFFFFFFF in (cd_size, cd_off):
            j = tail.rfind(b"PK\x06\x07", 0, i)
            if j < 0:
                raise FetchError("ZIP64 locator missing")
            _sig, z64_disk, z64_off, _ndisks = struct.unpack("<IIQI", tail[j:j + 20])
            rec = self.src.read(self._abs(z64_disk, z64_off), 56)
            if rec[:4] != b"PK\x06\x06":
                raise FetchError("ZIP64 end record missing")
            (_s, _rs, _vm, _vn, last_disk, cd_disk, _nd, n_total, cd_size, cd_off) = struct.unpack(
                "<IQHHIIQQQQ", rec[:56])
        if self.multi and last_disk + 1 != len(self.src.parts):
            raise FetchError(f"split ZIP says {last_disk + 1} parts, given {len(self.src.parts)}")
        cd = self.src.read(self._abs(cd_disk, cd_off), cd_size)
        p = 0
        for _ in range(n_total):
            if cd[p:p + 4] != b"PK\x01\x02":
                raise FetchError("bad central directory entry")
            (_sig, _vm, _vn, _fl, method, _t, _d, crc, csize, usize, nlen, xlen, clen, disk, _ia, _ea,
             loff) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
            name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
            extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
            if 0xFFFFFFFF in (csize, usize, loff) or disk == 0xFFFF:
                usize, csize, loff, disk = _zip64_extra(extra, usize, csize, loff, disk)
            self.entries[name] = ZipEntry(name, method, crc, csize, usize, disk, loff)
            p += 46 + nlen + xlen + clen

    def names(self) -> List[str]:
        return list(self.entries)

    def read(self, name: str) -> bytes:
        e = self.entries[name]
        base = self._abs(e.disk, e.local_offset)
        hdr = self.src.read(base, 30)
        if hdr[:4] != b"PK\x03\x04":
            raise FetchError(f"bad local header for {name}")
        nlen, xlen = struct.unpack("<HH", hdr[26:30])
        raw = self.src.read(base + 30 + nlen + xlen, e.comp_size)
        if e.method == 0:
            data = raw
        elif e.method == 8:
            data = zlib.decompressobj(-15).decompress(raw)
        else:
            raise FetchError(f"{name}: unsupported compression method {e.method}")
        if len(data) != e.size or (zlib.crc32(data) & 0xFFFFFFFF) != e.crc:
            raise FetchError(f"{name}: CRC/size check failed")
        return data


def _zip64_extra(extra: bytes, usize: int, csize: int, loff: int, disk: int):
    p = 0
    while p + 4 <= len(extra):
        hid, hlen = struct.unpack("<HH", extra[p:p + 4])
        body = extra[p + 4:p + 4 + hlen]
        if hid == 1:
            q = 0
            if usize == 0xFFFFFFFF:
                usize = struct.unpack("<Q", body[q:q + 8])[0]
                q += 8
            if csize == 0xFFFFFFFF:
                csize = struct.unpack("<Q", body[q:q + 8])[0]
                q += 8
            if loff == 0xFFFFFFFF:
                loff = struct.unpack("<Q", body[q:q + 8])[0]
                q += 8
            if disk == 0xFFFF:
                disk = struct.unpack("<I", body[q:q + 4])[0]
            break
        p += 4 + hlen
    return usize, csize, loff, disk


# ---------------------------------------------------------------- tar streams
def _tar_name(hdr: bytes) -> str:
    name = hdr[0:100].split(b"\0", 1)[0]
    if hdr[257:263] == b"ustar\0":  # POSIX ustar: prefix field
        prefix = hdr[345:500].split(b"\0", 1)[0]
        if prefix:
            name = prefix + b"/" + name
    return name.decode("utf-8", "replace")


def _tar_size(field: bytes) -> int:
    if field[0] & 0x80:  # GNU base-256
        v = int.from_bytes(field, "big")
        return v & ((1 << (8 * len(field) - 1)) - 1)
    s = field.split(b"\0", 1)[0].strip()
    return int(s, 8) if s else 0


def stream_tar_members(open_at: Callable[[int], io.RawIOBase], want: Callable[[str], bool],
                       done: Callable[[], bool] = lambda: False, tries: int = 6,
                       skip_hint: Optional[Callable[[str], bool]] = None,
                       ) -> Iterator[Tuple[str, bytes]]:
    """Walk an uncompressed tar from a byte stream that can be re-opened at any
    offset (HTTP Range), yielding (name, bytes) for wanted regular files.

    On a broken connection it re-opens at the start of the member it was
    reading, so a long walk resumes instead of starting over. `done()` lets
    the caller stop early.
    """
    offset = 0
    attempt = 0
    while True:
        try:
            with open_at(offset) as r:
                pending_name: Optional[str] = None
                while True:
                    if done():
                        return
                    hdr = _read_exact(r, 512)
                    if len(hdr) < 512 or hdr == b"\0" * 512:
                        return
                    size = _tar_size(hdr[124:136])
                    kind = hdr[156:157]
                    padded = (size + 511) // 512 * 512
                    if kind in (b"L", b"x"):
                        body = _read_exact(r, padded)
                        if len(body) < padded:
                            raise FetchError("truncated tar extension header")
                        if kind == b"L":
                            pending_name = body[:size].split(b"\0", 1)[0].decode("utf-8", "replace")
                        else:
                            pending_name = _pax_path(body[:size]) or pending_name
                        offset += 512 + padded
                        continue
                    name = pending_name or _tar_name(hdr)
                    pending_name = None
                    if kind in (b"0", b"\0") and want(name):
                        data = _read_exact(r, padded)
                        if len(data) < padded:
                            raise FetchError(f"truncated member {name}")
                        offset += 512 + padded
                        attempt = 0
                        yield name, data[:size]
                    else:
                        _skip(r, padded)
                        offset += 512 + padded
            return
        except (urllib.error.URLError, OSError, EOFError, FetchError) as e:
            attempt += 1
            if attempt >= tries:
                raise FetchError(f"tar walk failed at byte {offset}: {e}") from e
            log(f"tar walk broke at byte {offset} ({type(e).__name__}: {e}); resuming ({attempt}/{tries})")
            time.sleep(min(60, 3 * 2 ** attempt))


def _pax_path(body: bytes) -> Optional[str]:
    p = 0
    while p < len(body):
        sp = body.find(b" ", p)
        if sp < 0:
            break
        n = int(body[p:sp])
        rec = body[sp + 1:p + n - 1]
        k, _, v = rec.partition(b"=")
        if k == b"path":
            return v.decode("utf-8", "replace")
        p += n
    return None


def _read_exact(r, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        b = r.read(n - len(buf))
        if not b:
            break
        buf += b
    return bytes(buf)


def _skip(r, n: int) -> None:
    while n > 0:
        b = r.read(min(n, CHUNK))
        if not b:
            raise FetchError("stream ended inside a tar member")
        n -= len(b)


def http_open_at(url: str) -> Callable[[int], io.RawIOBase]:
    def opener(offset: int):
        r = _request(url, offset if offset else None)
        if offset and r.status != 206:
            r.close()
            raise FetchError(f"{url}: server did not honour Range")
        return r
    return opener
