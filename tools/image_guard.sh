#!/bin/sh
# Build guard for Sunbol's images (demo Space and docker/Dockerfile).
# Fails the build if the image would carry a GPL component that Sunbol added:
# PyAV, an ffmpeg program, or FFmpeg/x264/x265 libraries under site-packages.
# Then runs the licence gate in --image mode.
# Usage: sh image_guard.sh /path/to/licence_gate.py
set -eu
GATE="${1:?usage: image_guard.sh /path/to/licence_gate.py}"
fail() { echo "image_guard: FAIL: $*" >&2; exit 1; }

python -I -c "import importlib.util,sys; sys.exit(importlib.util.find_spec('av') is not None)" \
  || fail "PyAV (av) is installed; install faster-whisper with --no-deps"
if command -v ffmpeg >/dev/null 2>&1; then fail "an ffmpeg program is on PATH"; fi

SITE="$(python -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
PLAT="$(python -I -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')"
hits="$(find "$SITE" "$PLAT" \( -iname '*x264*' -o -iname '*x265*' -o -name 'libpostproc*' -o -name 'libav*' \) -print 2>/dev/null | sort -u)"
[ -z "$hits" ] || fail "GPL or FFmpeg libraries found: $hits"

for f in /usr/share/doc/sunbol/NOTICE /usr/share/doc/sunbol/MODEL_LICENSES.md \
         /usr/share/licenses/sunbol-thirdparty/LGPL-2.1.txt /usr/share/licenses/sunbol-thirdparty/LGPL-2.0.txt \
         /usr/share/licenses/sunbol-thirdparty/SOURCES.md; do
  [ -s "$f" ] || fail "missing licence file $f"
done

python -I "$GATE" --image
echo "image_guard: ok (Sunbol adds no GPL component apart from GCC runtime libraries)"
