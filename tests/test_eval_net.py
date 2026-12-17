"""Download robustness: range resume, hash checks, remote/split ZIP reading,
tar walking with resume. Uses in-memory sources and a loopback HTTP server;
nothing leaves the machine."""
import hashlib
import http.server
import io
import struct
import sys
import tarfile
import threading
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from eval import _net  # noqa: E402
from eval._net import FetchError, MultiPartSource, RangeSource, RemoteZip  # noqa: E402


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(_net.time, "sleep", lambda s: None)


def mem_source(b: bytes) -> RangeSource:
    return RangeSource("mem", size=len(b), reader=lambda o, n: b[o:o + n])


def make_zip(files, method=zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def split_zip(b: bytes, cut: int):
    """Turn a normal ZIP into a 2-part split ZIP (cut inside the member data)."""
    eocd = b.rfind(b"PK\x05\x06")
    (_s, _d, _cd, _n1, n, cd_size, cd_off, clen) = struct.unpack("<IHHHHIIH", b[eocd:eocd + 22])
    assert cut < cd_off
    cd = bytearray(b[cd_off:cd_off + cd_size])
    p = 0
    for _ in range(n):
        nlen, xlen, clen2 = struct.unpack("<HHH", cd[p + 28:p + 34])
        loff = struct.unpack("<I", cd[p + 42:p + 46])[0]
        disk = 0 if loff < cut else 1
        struct.pack_into("<H", cd, p + 34, disk)
        struct.pack_into("<I", cd, p + 42, loff - (cut if disk else 0))
        p += 46 + nlen + xlen + clen2
    new_eocd = struct.pack("<IHHHHIIH", 0x06054B50, 1, 1, n, n, cd_size, cd_off - cut, 0)
    part0 = b[:cut]
    part1 = b[cut:cd_off] + bytes(cd) + new_eocd
    return part0, part1


FILES = {"dir/a.wav": b"A" * 5000, "dir/b.wav": bytes(range(256)) * 40, "c.txt": b"hello"}


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_remote_zip_reads_single_members(method):
    b = make_zip(FILES, method)
    src = mem_source(b)
    z = RemoteZip(src)
    assert sorted(z.names()) == sorted(FILES)
    assert z.read("dir/b.wav") == FILES["dir/b.wav"]
    assert src.requests < 6  # tail + directory + member, never the whole archive


def test_remote_zip_split_archive_member_spanning_parts():
    b = make_zip(FILES, zipfile.ZIP_STORED)
    cut = b.find(b"A" * 100) + 2000  # inside a.wav's data
    p0, p1 = split_zip(b, cut)
    z = RemoteZip(MultiPartSource([mem_source(p0), mem_source(p1)]))
    for name, data in FILES.items():
        assert z.read(name) == data


def test_remote_zip_crc_failure_detected():
    b = bytearray(make_zip({"x.bin": b"0123456789" * 50}, zipfile.ZIP_STORED))
    i = b.find(b"0123456789")
    b[i] = ord("X")
    with pytest.raises(FetchError):
        RemoteZip(mem_source(bytes(b))).read("x.bin")


def test_remote_zip_rejects_non_zip():
    with pytest.raises(FetchError):
        RemoteZip(mem_source(b"\0" * 1000))


def test_zip64_extra_parsing():
    extra = struct.pack("<HH", 1, 24) + struct.pack("<QQQ", 5_000_000_000, 4_000_000_000, 7_000_000_000)
    assert _net._zip64_extra(extra, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0) == (
        5_000_000_000, 4_000_000_000, 7_000_000_000, 0)


def make_tar(members) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def test_stream_tar_walk_resumes_after_break_and_handles_long_names():
    long = "kb/hindi/test/audio/" + "x" * 150 + ".m4a"
    members = [("kb/punjabi/test/audio/p.m4a", b"P" * 3000), (long, b"L" * 700),
               ("kb/hindi/test/audio/h.m4a", b"H" * 1234)]
    blob = make_tar(members)
    calls = []

    class Flaky(io.BytesIO):
        def __init__(self, data, fail_after):
            super().__init__(data)
            self.left = fail_after

        def read(self, n=-1):
            if self.left is not None:
                if self.left <= 0:
                    raise ConnectionResetError("boom")
                n = min(n if n >= 0 else 10 ** 9, self.left)
                self.left -= n
            return super().read(n)

        def __exit__(self, *a):
            return False

    def open_at(off):
        calls.append(off)
        return Flaky(blob[off:], 4000 if len(calls) == 1 else None)

    got = dict(_net.stream_tar_members(open_at, want=lambda n: "/hindi/" in n))
    assert got == {long: b"L" * 700, "kb/hindi/test/audio/h.m4a": b"H" * 1234}
    assert len(calls) == 2 and calls[1] > 0  # resumed at a member boundary, not from zero


class RangeHandler(http.server.BaseHTTPRequestHandler):
    payload = b""
    honour_range = True
    cut_first_at = None
    served = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        rng = self.headers.get("Range")
        start, end = 0, len(self.payload) - 1
        if rng and self.honour_range:
            a, _, b = rng.split("=")[1].partition("-")
            start = int(a)
            end = int(b) if b else end
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.payload)}")
        else:
            self.send_response(200)
        body = self.payload[start:end + 1]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        type(self).served.append(start)
        if type(self).cut_first_at is not None:
            n = type(self).cut_first_at
            type(self).cut_first_at = None
            self.wfile.write(body[:n])
            self.wfile.flush()
            self.connection.shutdown(2)
            return
        self.wfile.write(body)


@pytest.fixture
def server(monkeypatch):
    for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    RangeHandler.payload = bytes(range(256)) * 4000
    RangeHandler.honour_range = True
    RangeHandler.cut_first_at = None
    RangeHandler.served = []
    httpd = http.server.HTTPServer(("127.0.0.1", 0), RangeHandler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/f.bin"
    httpd.shutdown()


def test_download_resumes_a_broken_transfer(server, tmp_path):
    RangeHandler.cut_first_at = 300_000
    p = RangeHandler.payload
    sha, n = _net.download(server, tmp_path / "f.bin", sha256=hashlib.sha256(p).hexdigest(), size=len(p))
    assert n == len(p) and (tmp_path / "f.bin").read_bytes() == p
    assert RangeHandler.served[0] == 0 and RangeHandler.served[-1] > 0
    assert not (tmp_path / "f.bin.part").exists()


def test_download_resumes_existing_part_file(server, tmp_path):
    p = RangeHandler.payload
    (tmp_path / "f.bin.part").write_bytes(p[:1000])
    _net.download(server, tmp_path / "f.bin", md5=hashlib.md5(p).hexdigest(), size=len(p))
    assert RangeHandler.served == [1000]


def test_download_restarts_when_range_is_ignored(server, tmp_path):
    RangeHandler.honour_range = False
    p = RangeHandler.payload
    (tmp_path / "f.bin.part").write_bytes(b"junk" * 10)
    _net.download(server, tmp_path / "f.bin", size=len(p))
    assert (tmp_path / "f.bin").read_bytes() == p


def test_download_hash_mismatch_removes_partial(server, tmp_path):
    with pytest.raises(FetchError):
        _net.download(server, tmp_path / "f.bin", sha256="0" * 64)
    assert not (tmp_path / "f.bin").exists() and not (tmp_path / "f.bin.part").exists()


def test_range_source_over_http(server):
    src = RangeSource(server)
    assert src.size == len(RangeHandler.payload)
    assert src.read(1000, 10) == RangeHandler.payload[1000:1010]


def test_retry_gives_up_fast_on_404():
    import urllib.error

    def boom():
        raise urllib.error.HTTPError("u", 404, "nf", {}, None)
    with pytest.raises(FetchError, match="404"):
        _net.retry(boom, "x")
