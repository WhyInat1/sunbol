"""Packaging checks: the Space build, versions, dependencies and the licence gate.

The Space build test copies the working tree into a fresh git repository in a
temporary folder, commits it (with commit signing switched off for that repo
only, so it works on machines that sign by default) and runs
tools/build_space.sh there, exactly as a release would.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import licence_gate  # noqa: E402

WHEEL = "sunbol-0.1.0a1-py3-none-any.whl"
DENIED_DEPS = {"kokoro", "kokoro-onnx", "phonemizer", "phonemizer-fork", "espeakng-loader", "openai-whisper",
               "ai4bharat-transliteration", "fairseq", "piper-tts", "num2words"}

STUB_PYPROJECT = """\
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "sunbol"
version = "0.1.0a1"
license = "MIT"
requires-python = ">=3.10"

[tool.setuptools]
package-dir = { "" = "python" }

[tool.setuptools.packages.find]
where = ["python"]
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def _files(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        check=True, capture_output=True,
    ).stdout.decode()
    return [p for p in out.split("\0") if p and (root / p).is_file()]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if not shutil.which("git") or not shutil.which("node") or not shutil.which("npm"):
        pytest.skip("needs git, node and npm")
    if not (ROOT / "js/node_modules/.bin/tsc").exists():
        pytest.skip("run `npm ci --ignore-scripts` in js/ first")
    repo = tmp_path_factory.mktemp("space-build") / "repo"
    repo.mkdir()
    for f in _files(ROOT):
        dst = repo / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst)
    stub = not (repo / "pyproject.toml").exists()
    if stub:  # this branch has no Python package yet: build a stand-in so the pipeline is still tested
        (repo / "pyproject.toml").write_text(STUB_PYPROJECT)
        pkg = repo / "python/sunbol"
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text('__version__ = "0.1.0a1"\n')
    _git(repo, "init", "-q")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "config", "tag.gpgsign", "false")
    _git(repo, "config", "user.name", "Sunbol test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "test build")
    (repo / "js/node_modules").symlink_to(ROOT / "js/node_modules", target_is_directory=True)
    env = {**os.environ, "PYTHON": sys.executable}
    run = lambda: subprocess.run(["bash", "tools/build_space.sh"], cwd=repo, env=env, capture_output=True, text=True, timeout=600)
    first = run()
    assert first.returncode == 0, first.stdout + first.stderr
    sha1 = (repo / "space/vendor/sunbol.txt").read_text()
    second = run()
    assert second.returncode == 0, second.stdout + second.stderr
    return {"repo": repo, "stub": stub, "sha_first": sha1, "log": first.stdout}


def test_build_space_writes_the_wheel_and_a_matching_pin(built):
    repo = built["repo"]
    whl = repo / "space/vendor" / WHEEL
    assert whl.exists()
    pin = (repo / "space/vendor/sunbol.txt").read_text()
    assert pin == f"{hashlib.sha256(whl.read_bytes()).hexdigest()}  {WHEEL}\n"
    if shutil.which("sha256sum"):
        subprocess.run(["sha256sum", "-c", "sunbol.txt"], cwd=repo / "space/vendor", check=True, capture_output=True)
    assert list((repo / "space/vendor").glob("*.whl")) == [whl]


def test_build_space_refuses_a_shallow_clone(built, tmp_path):
    full, shallow = tmp_path / "full", tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", str(built["repo"]), str(full)], check=True, capture_output=True)
    _git(full, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
         "commit", "-q", "--allow-empty", "-m", "second")
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{full}", str(shallow)], check=True, capture_output=True)
    assert _git(shallow, "rev-parse", "--is-shallow-repository").strip() == "true"
    r = subprocess.run(["bash", "tools/build_space.sh"], cwd=shallow, capture_output=True, text=True, timeout=120,
                       env={**os.environ, "PYTHON": sys.executable})
    assert r.returncode != 0 and "unshallow the clone" in r.stderr, r.stdout + r.stderr
    assert not (shallow / "space/vendor/sunbol-0.1.0a1-py3-none-any.whl").exists()


def test_wheel_build_is_reproducible(built):
    assert (built["repo"] / "space/vendor/sunbol.txt").read_text() == built["sha_first"]


def test_wheel_has_no_audio_or_weights(built):
    names = zipfile.ZipFile(built["repo"] / "space/vendor" / WHEEL).namelist()
    bad = [n for n in names if re.search(r"\.(wav|mp3|flac|ogg|opus|m4a|onnx|bin|pt|safetensors|zip|tar(\.gz)?)$", n, re.I)]
    assert not bad


def test_build_space_copies_the_js_client(built):
    repo = built["repo"]
    for f in ("index.js", "client.js", "errors.js"):
        a = repo / "space/static/vendor/sunbol" / f
        assert a.exists(), f
        assert a.read_bytes() == (repo / "js/dist" / f).read_bytes()


def test_build_space_fills_legal_and_config(built):
    repo = built["repo"]
    for f in ("NOTICE", "MODEL_LICENSES.md", "SOURCES.md", "GCC-exception-3.1.txt", "licence_gate.py", "image_guard.sh"):
        a = repo / "space/legal" / f
        assert a.exists(), f
    assert (repo / "space/legal/NOTICE").read_bytes() == (repo / "NOTICE").read_bytes()
    assert (repo / "space/static/space-config.json").read_bytes() == (repo / "space/space-config.json").read_bytes()


def test_build_space_leaves_generated_files_current(built):
    r = subprocess.run([sys.executable, "tools/make_matrix.py", "--check"], cwd=built["repo"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_space_dockerfile_checks_the_pin_before_installing():
    df = (ROOT / "space/Dockerfile").read_text()
    check = df.index("sha256sum -c sunbol.txt")
    install = df.index("pip install")
    assert check < install
    assert "USER user" in df and "7860" in df
    req = (ROOT / "space/requirements.txt").read_text()
    assert f"./vendor/{WHEEL}[" in req


# ---------------------------------------------------------------- versions and dependencies


def test_js_package_metadata():
    pkg = json.loads((ROOT / "js/package.json").read_text())
    assert pkg["name"] == "sunbol"
    assert pkg["version"] == "0.1.0-alpha.1"
    assert pkg["license"] == "MIT"
    assert not pkg.get("dependencies"), "the client has no runtime dependencies"
    assert pkg["devDependencies"] == {"typescript": "6.0.3"}, "only the reviewed TypeScript, pinned exactly"
    for k in ("test", "build", "check-pack"):
        assert k in pkg["scripts"]
    assert {"dist", "README.md", "LICENSE", "NOTICE"} <= set(pkg["files"]), "credits travel with the npm package"
    assert "copy-license.mjs" in pkg["scripts"]["prepack"]
    lock = json.loads((ROOT / "js/package-lock.json").read_text())
    assert set(lock["packages"]) == {"", "node_modules/typescript"}


def test_python_package_metadata():
    pp = ROOT / "pyproject.toml"
    if not pp.exists():
        pytest.skip("pyproject.toml is not on this branch yet")
    meta = tomllib.loads(pp.read_text())["project"]
    assert meta["name"] == "sunbol"
    assert meta["version"] == "0.1.0a1"
    lic = meta.get("license")
    assert (lic if isinstance(lic, str) else lic.get("text", "")) == "MIT"
    extras = meta.get("optional-dependencies", {})
    assert "whisper" in extras and "server" in extras
    deps = list(meta.get("dependencies", [])) + [d for v in extras.values() for d in v]
    names = {licence_gate._req_name(d) for d in deps}
    assert not names & DENIED_DEPS, f"not cleared for use: {sorted(names & DENIED_DEPS)}"


# ---------------------------------------------------------------- licence gate


@pytest.mark.parametrize(
    "name,texts,verdict",
    [
        ("x", ["MIT"], "ok"),
        ("x", ["Apache-2.0 OR MIT"], "ok"),
        ("x", ["BSD-3-Clause"], "ok"),
        ("x", ["BSD License"], "ok"),
        ("x", ["Apache Software License"], "ok"),
        ("x", ["Mozilla Public License 2.0 (MPL 2.0)"], "ok"),
        ("x", ["GPL-3.0-or-later"], "fail"),
        ("x", ["GNU General Public License v3 (GPLv3)"], "fail"),
        ("x", ["AGPL-3.0"], "fail"),
        ("x", ["MIT", "GNU General Public License (GPL)"], "fail"),
        ("x", ["LGPL-2.1"], "fail"),
        ("soundfile", ["BSD License"], "exception"),
        ("somelgpl", ["GNU Library or Lesser General Public License (LGPL)"], "fail"),
        ("phonemizer", ["GPL-3.0"], "fail"),
        ("x", [], "fail"),
        ("x", ["Proprietary"], "fail"),
    ],
)
def test_licence_gate_classifies(name, texts, verdict):
    assert licence_gate.classify(name, texts)[0] == verdict


def test_licence_gate_runs_on_installed_packages():
    r = subprocess.run([sys.executable, str(ROOT / "tools/licence_gate.py"), "pytest", "--json"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    rep = json.loads(r.stdout)
    assert rep["checked"] >= 1 and rep["failed"] == 0
    r = subprocess.run([sys.executable, str(ROOT / "tools/licence_gate.py"), "no-such-package-xyz"], capture_output=True, text=True)
    assert r.returncode == 2


# ---------------------------------------------------------------- native libraries inside wheels


class _Meta(dict):
    def get_all(self, k):
        v = self.get(k)
        return v if isinstance(v, list) else ([v] if v else [])


class FakeDist:
    def __init__(self, name, files, licence="MIT"):
        self.metadata = _Meta({"Name": name, "License-Expression": licence, "Classifier": []})
        self.version = "1.0"
        self.files = files
        self.requires = []


@pytest.mark.parametrize(
    "lib,cat",
    [
        ("libsndfile_x86_64.so", "lgpl"),
        ("libx264-d6533a8d.so.165", "gpl"),
        ("libx265-eebb7db1.so.217", "gpl"),
        ("libpostproc-1.so.58", "gpl"),
        ("libavcodec-d61378e8.so.63.1.102", "lgpl"),
        ("libgfortran-83c28eba.so.5.0.0", "runtime-exception"),
        ("libgomp-e985bcbb.so.1.0.0", "runtime-exception"),
        ("libscipy_openblas64_-f48b354e.so", "permissive"),
        ("libonnxruntime.so.1.29.0", "permissive"),
        ("libmystery.so.1", "unknown"),
    ],
)
def test_native_library_table(lib, cat):
    assert licence_gate.classify_native(lib)[1] == cat


def test_native_scan_ignores_python_extensions():
    assert not licence_gate._is_native("numpy/_core/_multiarray_umath.cpython-313-x86_64-linux-gnu.so")
    assert not licence_gate._is_native("tokenizers/tokenizers.abi3.so")
    assert licence_gate._is_native("numpy.libs/libgfortran-83c28eba.so.5.0.0")
    assert licence_gate._is_native("_soundfile_data/libsndfile_x86_64.so")
    assert licence_gate._is_native("onnxruntime/capi/libonnxruntime.so.1.29.0")


def test_pyav_gpl_is_pip_only_normally_and_fails_in_image_mode():
    av = FakeDist("av", ["av.libs/libx264-d6533a8d.so.165", "av.libs/libavcodec-1.so.63", "av/_core.cpython-313-x86_64-linux-gnu.so"], "BSD-3-Clause")
    normal = {r["name"]: r["verdict"] for r in licence_gate.native_rows(av, image=False)}
    assert normal == {"av:libx264-d6533a8d.so.165": "pip-only", "av:libavcodec-1.so.63": "ok"}
    image = {r["name"]: r["verdict"] for r in licence_gate.native_rows(av, image=True)}
    assert image["av:libx264-d6533a8d.so.165"] == "fail"
    other = FakeDist("somepkg", ["somepkg.libs/libx265-1.so.1"])
    assert licence_gate.native_rows(other, image=False)[0]["verdict"] == "fail", "GPL outside PyAV always fails"
    odd = FakeDist("somepkg", ["somepkg.libs/libmystery.so.1"])
    assert licence_gate.native_rows(odd, image=False)[0]["verdict"] == "review"
    assert licence_gate.native_rows(odd, image=True)[0]["verdict"] == "fail"


def test_image_mode_rejects_pyav_itself(monkeypatch):
    dists = [FakeDist("av", [], "BSD-3-Clause"), FakeDist("numpy", ["numpy.libs/libgfortran-1.so.5"], "BSD-3-Clause")]
    monkeypatch.setattr(licence_gate.metadata, "distributions", lambda: dists)
    assert licence_gate.main(["--image", "--json"]) == 1
    dists.pop(0)
    assert licence_gate.main(["--image", "--json"]) == 0
