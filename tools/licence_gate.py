#!/usr/bin/env python3
"""Licence gate: check installed Python distributions and the native libraries inside them.

By default it checks Sunbol and everything it pulls in (all extras), as
installed in this environment. Each distribution's licence is read from its
metadata (License-Expression, License, then classifiers) and must be on the
allow-list, or be a named exception with a reason. GPL and AGPL packages always fail.

It also lists the native libraries bundled inside each installed wheel
(`*.libs/`, `_soundfile_data/`, any other .so/.dylib/.dll in RECORD that is not
the package's own Python extension) and looks each one up in a table of known
licences. In normal mode, PyAV's GPL encoders are reported as "pip-only,
excluded from images" and libraries missing from the table are flagged for
review. In --image mode (run inside Sunbol's Docker images) every installed
distribution is checked, and any GPL library that does not carry the GCC
Runtime Library Exception, any library missing from the table, or PyAV itself
fails the gate. GCC runtime libraries (libgfortran in numpy, libgomp in
ctranslate2) pass as "runtime-exception".

  python3 tools/licence_gate.py               # sunbol's dependency closure
  python3 tools/licence_gate.py numpy pytest  # these packages and their dependencies
  python3 tools/licence_gate.py --all         # every installed distribution
  python3 tools/licence_gate.py --image       # inside an image: strict, everything installed
  python3 tools/licence_gate.py --json        # machine-readable report

Exit 0 when everything passes, 1 otherwise, 2 if nothing was checked.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from importlib import metadata

# Permissive licences: fine to depend on and to ship.
ALLOW = {
    "MIT": "MIT",
    "MIT-0": "MIT",
    "BSD": "BSD",
    "BSD-2-Clause": "BSD",
    "BSD-3-Clause": "BSD",
    "0BSD": "BSD",
    "Apache-2.0": "Apache-2.0",
    "ISC": "ISC",
    "PSF-2.0": "PSF",
    "Python-2.0": "PSF",
    "Unlicense": "Unlicense",
    "CC0-1.0": "CC0",
    "Zlib": "Zlib",
    "HPND": "HPND",
    # File-level copyleft only; used unmodified (certifi, tqdm's MPL part).
    "MPL-2.0": "MPL-2.0",
}

# Allowed only by name, because the licence needs a reason on record.
EXCEPTIONS = {
    "soundfile": "BSD-3-Clause; its wheel bundles libsndfile and codecs (LGPL), used unmodified",
    "av": "BSD-3-Clause bindings; its wheel bundles FFmpeg (LGPL) and x264/x265 (GPL). pip-only, excluded from images",
}

# Packages that must never be inside a Sunbol image.
IMAGE_FORBIDDEN = {"av": "PyAV bundles GPL encoders (x264, x265); Sunbol's images leave it out"}

# Native libraries bundled inside wheels: (name pattern, licence, category).
# Categories: permissive | lgpl | runtime-exception (GPL with the GCC Runtime
# Library Exception, which puts no GPL duties on programs that use it) | gpl.
NATIVE_LIBS = [
    (r"^libonnxruntime", "MIT", "permissive"),
    (r"^libctranslate2", "MIT", "permissive"),
    (r"^libscipy_openblas|^libopenblas", "BSD-3-Clause", "permissive"),
    (r"^libgfortran", "GPL-3.0-or-later WITH GCC-exception-3.1", "runtime-exception"),
    (r"^libgomp", "GPL-3.0-or-later WITH GCC-exception-3.1", "runtime-exception"),
    (r"^libgcc_s", "GPL-3.0-or-later WITH GCC-exception-3.1", "runtime-exception"),
    (r"^libstdc\+\+", "GPL-3.0-or-later WITH GCC-exception-3.1", "runtime-exception"),
    (r"^libquadmath", "LGPL-2.1-or-later", "lgpl"),
    (r"^libsndfile", "LGPL-2.1-or-later (bundles FLAC, Ogg, Vorbis, Opus: BSD-3-Clause; mpg123: LGPL-2.1; LAME: LGPL-2.0-or-later)", "lgpl"),
    (r"^libffi", "MIT", "permissive"),
    (r"^libz\b|^libz-|^libz\.so", "Zlib", "permissive"),
    (r"^libiomp5|^libomp", "Apache-2.0 WITH LLVM-exception", "permissive"),
    (r"^libcrypto|^libssl", "Apache-2.0", "permissive"),
    # Inside PyAV's wheel (pip-only; never in an image).
    (r"^libav(codec|device|filter|format|util)|^libsw(resample|scale)", "LGPL-3.0-or-later (FFmpeg)", "lgpl"),
    (r"^libpostproc", "GPL-2.0-or-later (FFmpeg postproc)", "gpl"),
    (r"^libx264", "GPL-2.0-or-later", "gpl"),
    (r"^libx265", "GPL-2.0-or-later", "gpl"),
    (r"^libgnutls", "LGPL-2.1-or-later", "lgpl"),
    (r"^libnettle|^libhogweed", "LGPL-3.0-or-later OR GPL-2.0-or-later", "lgpl"),
    (r"^libgmp", "LGPL-3.0-or-later OR GPL-2.0-or-later", "lgpl"),
    (r"^libunistring", "LGPL-3.0-or-later OR GPL-2.0-or-later", "lgpl"),
    (r"^libopus", "BSD-3-Clause", "permissive"),
    (r"^libvpx", "BSD-3-Clause", "permissive"),
    (r"^libdav1d", "BSD-2-Clause", "permissive"),
    (r"^libSvtAv1Enc", "BSD-3-Clause-Clear", "permissive"),
    (r"^libvmaf", "BSD-2-Clause-Patent", "permissive"),
    (r"^libvpl", "MIT", "permissive"),
    (r"^libwebp|^libsharpyuv", "BSD-3-Clause", "permissive"),
    (r"^libxcb|^libXau", "MIT", "permissive"),
    (r"^libdrm", "MIT", "permissive"),
    (r"^libasound", "LGPL-2.1-or-later", "lgpl"),
]
OWN_EXTENSION = re.compile(r"\.(cpython|pypy)[^/]*\.(so|pyd)$|\.abi3\.so$|\.pyd$")

DENY = re.compile(r"\b(A?GPL|GNU (Affero )?General Public)\b(?!.*Lesser)", re.I)
LGPL = re.compile(r"\bLGPL|Lesser General Public", re.I)

# Map free-text licence strings and classifiers to SPDX ids.
TEXT_MAP = [
    (re.compile(r"^mit\b|\bmit license\b|^expat", re.I), "MIT"),
    (re.compile(r"apache", re.I), "Apache-2.0"),
    (re.compile(r"bsd[- ]?3|new bsd|modified bsd|bsd-3-clause|3-clause", re.I), "BSD-3-Clause"),
    (re.compile(r"bsd[- ]?2|simplified bsd|2-clause", re.I), "BSD-2-Clause"),
    (re.compile(r"^bsd\b|\bbsd license\b", re.I), "BSD"),
    (re.compile(r"\bisc\b", re.I), "ISC"),
    (re.compile(r"python software foundation|\bpsf\b", re.I), "PSF-2.0"),
    (re.compile(r"mozilla public license 2|mpl[- ]?2", re.I), "MPL-2.0"),
    (re.compile(r"cc0|public domain", re.I), "CC0-1.0"),
    (re.compile(r"unlicense", re.I), "Unlicense"),
    (re.compile(r"zlib", re.I), "Zlib"),
    (re.compile(r"\bhpnd\b|historical permission", re.I), "HPND"),
]


def _name(dist) -> str:
    return re.sub(r"[-_.]+", "-", (dist.metadata["Name"] or "")).lower()


def raw_licence(dist) -> list[str]:
    md = dist.metadata
    out = []
    expr = md.get("License-Expression")
    if expr:
        out.append(expr.strip())
    lic = md.get("License")
    if lic and len(lic) < 200 and lic.strip().upper() not in ("UNKNOWN", ""):
        out.append(lic.strip().splitlines()[0])
    for c in md.get_all("Classifier") or []:
        if c.startswith("License ::") and "OSI Approved" != c.split("::")[-1].strip():
            out.append(c.split("::")[-1].strip())
    return out


def spdx_ids(texts: list[str]) -> set[str]:
    ids: set[str] = set()
    for t in texts:
        # Split SPDX expressions such as "MIT OR Apache-2.0" or "BSD-3-Clause AND MIT".
        for part in re.split(r"\s+(?:OR|AND|WITH)\s+|[()/,;]", t):
            part = part.strip()
            if not part:
                continue
            if part in ALLOW:
                ids.add(part)
                continue
            if LGPL.search(part):
                ids.add("LGPL")
                continue
            if DENY.search(part):
                ids.add("GPL")
                continue
            for rx, spdx in TEXT_MAP:
                if rx.search(part):
                    ids.add(spdx)
                    break
    return ids


def classify(name: str, texts: list[str]) -> tuple[str, str]:
    """Return (verdict, reason). verdict is 'ok', 'exception' or 'fail'."""
    ids = spdx_ids(texts)
    joined = " | ".join(texts) or "no licence in metadata"
    if "GPL" in ids:
        return "fail", f"GPL/AGPL: {joined}"
    if name in EXCEPTIONS:
        return "exception", EXCEPTIONS[name]
    if "LGPL" in ids:
        return "fail", f"LGPL needs a named exception: {joined}"
    allowed = {i for i in ids if i in ALLOW}
    if allowed:
        return "ok", ", ".join(sorted({ALLOW[i] for i in allowed}))
    return "fail", f"unknown licence: {joined}"


def _is_native(path: str) -> bool:
    parts = path.replace("\\", "/").split("/")
    name = parts[-1]
    if OWN_EXTENSION.search(path):
        return False
    bundled_dir = any(p.endswith(".libs") or p == "_soundfile_data" for p in parts[:-1])
    is_lib = bool(re.search(r"\.(so(\.[0-9.]+)?|dylib|dll)$", name))
    return is_lib and (bundled_dir or name.startswith("lib") or name.endswith((".dylib", ".dll")))


def classify_native(libname: str) -> tuple[str, str]:
    """(licence, category) for a bundled native library, or ('', 'unknown')."""
    for rx, spdx, cat in NATIVE_LIBS:
        if re.search(rx, libname):
            return spdx, cat
    return "", "unknown"


def native_rows(dist, *, image: bool) -> list[dict]:
    rows = []
    pkg = _name(dist)
    for f in dist.files or []:
        path = str(f)
        if not _is_native(path):
            continue
        lib = path.replace("\\", "/").split("/")[-1]
        spdx, cat = classify_native(lib)
        if cat in ("permissive", "lgpl", "runtime-exception"):
            verdict, reason = "ok", spdx
        elif cat == "gpl":
            if image:
                verdict, reason = "fail", f"GPL library in an image: {spdx}"
            elif pkg == "av":
                verdict, reason = "pip-only", f"{spdx}; pip-only, excluded from images"
            else:
                verdict, reason = "fail", f"GPL library: {spdx}"
        else:
            verdict = "fail" if image else "review"
            reason = "native library missing from the licence table"
        rows.append({"name": f"{pkg}:{lib}", "version": dist.version, "verdict": verdict, "reason": reason, "kind": "native"})
    return rows


def _req_name(req: str) -> str | None:
    m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", req)
    return re.sub(r"[-_.]+", "-", m.group(1)).lower() if m else None


def closure(roots: list[str], installed: dict, include_extras: bool) -> list[str]:
    seen: list[str] = []
    todo = [re.sub(r"[-_.]+", "-", r).lower() for r in roots]
    while todo:
        n = todo.pop()
        if n in seen or n not in installed:
            continue
        seen.append(n)
        for req in installed[n].requires or []:
            if "extra ==" in req and not (include_extras and n == "sunbol"):
                continue
            dep = _req_name(req)
            if dep and dep not in seen:
                todo.append(dep)
    return sorted(seen)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("packages", nargs="*", help="roots to check (default: sunbol with all extras)")
    ap.add_argument("--all", action="store_true", help="check every installed distribution")
    ap.add_argument("--image", action="store_true", help="strict mode for Sunbol's images (implies --all)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    installed = {}
    for d in metadata.distributions():
        n = _name(d)
        if n and n not in installed:
            installed[n] = d

    if args.all or args.image:
        names = sorted(installed)
    else:
        roots = args.packages or ["sunbol"]
        missing = [r for r in roots if re.sub(r"[-_.]+", "-", r).lower() not in installed]
        if missing:
            print(f"licence_gate: not installed: {', '.join(missing)}", file=sys.stderr)
            if len(missing) == len(roots):
                return 2
        names = closure(roots, installed, include_extras=True)
        names = [n for n in names if n != "sunbol"]  # our own code is MIT

    rows = []
    for n in names:
        verdict, reason = classify(n, raw_licence(installed[n]))
        if args.image and n in IMAGE_FORBIDDEN:
            verdict, reason = "fail", IMAGE_FORBIDDEN[n]
        rows.append({"name": n, "version": installed[n].version, "verdict": verdict, "reason": reason, "kind": "package"})
        rows.extend(native_rows(installed[n], image=args.image))
    bad = [r for r in rows if r["verdict"] == "fail"]

    if args.json:
        print(json.dumps({"checked": sum(1 for r in rows if r["kind"] == "package"), "native": sum(1 for r in rows if r["kind"] == "native"),
                          "failed": len(bad), "image": args.image, "rows": rows}, indent=1))
    else:
        for r in rows:
            mark = {"ok": "ok  ", "exception": "exc ", "fail": "FAIL", "pip-only": "pip ", "review": "?   "}[r["verdict"]]
            print(f"{mark} {r['name']}=={r['version']}: {r['reason']}")
        pk = sum(1 for r in rows if r["kind"] == "package")
        nat = len(rows) - pk
        review = sum(1 for r in rows if r["verdict"] == "review")
        mode = " (image mode)" if args.image else ""
        print(f"licence_gate{mode}: {pk} distributions and {nat} bundled native libraries checked, "
              f"{len(bad)} failed" + (f", {review} to review" if review else ""))
    if not rows:
        return 2
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
