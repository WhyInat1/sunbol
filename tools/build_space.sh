#!/usr/bin/env bash
# Build everything the demo Space needs, from a clean copy of the committed repo:
#   1. a fresh Sunbol wheel -> space/vendor/ plus its sha256 pin in space/vendor/sunbol.txt
#   2. the JavaScript client build -> space/static/vendor/sunbol/
#   3. the language table (tools/make_matrix.py)
#   4. space/static/space-config.json (copy of space/space-config.json, the one source
#      of what the demo offers) and space/legal/ (NOTICE, MODEL_LICENSES.md, the
#      third-party sources list, the image guard and the licence gate for the image)
#
# Usage: tools/build_space.sh [--worktree] [--js-only]
#   --worktree  build the wheel from the working tree instead of the last commit
#               (for trying changes; a release always builds from a commit)
#   --js-only   skip the wheel; only rebuild the JS client copy and the language table
set -euo pipefail

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
FROM_WORKTREE=0
JS_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --worktree) FROM_WORKTREE=1 ;;
    --js-only) JS_ONLY=1 ;;
    *) printf 'build_space: unknown option %s\n' "$arg" >&2; exit 2 ;;
  esac
done

WHEEL_NAME="sunbol-0.1.0a1-py3-none-any.whl"
VENDOR="$ROOT/space/vendor"
JS_OUT="$ROOT/space/static/vendor/sunbol"
PY="${PYTHON:-python3}"

say() { printf 'build_space: %s\n' "$*"; }
die() { printf 'build_space: error: %s\n' "$*" >&2; exit 1; }

if [[ $JS_ONLY -eq 0 ]]; then
[[ -f pyproject.toml ]] || die "pyproject.toml not found; the Python package is not in this checkout yet"

if [[ $FROM_WORKTREE -eq 0 && -n "$(git status --porcelain -- python pyproject.toml)" ]]; then
  say "note: python/ or pyproject.toml has uncommitted changes; they are NOT in this wheel (use --worktree to include them)"
fi

# Same bytes for the same wheel inputs: pin timestamps to the last commit that changed
# anything the wheel is built from, so committing the pin (space/vendor/sunbol.txt) or
# other non-wheel files does not change the wheel.
# A shallow clone hides that commit (its oldest commit looks like it added every file), so refuse it.
UNSHALLOW="unshallow the clone (git fetch --unshallow) or clone with full history, then run again"
[[ "$(git rev-parse --is-shallow-repository)" != "true" ]] \
  || die "this is a shallow clone, so the wheel time cannot be pinned to the right commit: $UNSHALLOW"
SOURCE_DATE_EPOCH="$(git log -1 --format=%ct -- python pyproject.toml README.md LICENSE NOTICE MODEL_LICENSES.md)"
[[ -n "$SOURCE_DATE_EPOCH" ]] \
  || die "no commit found that touches the wheel inputs, so the wheel time cannot be pinned: $UNSHALLOW"
export SOURCE_DATE_EPOCH

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/src" "$TMP/dist"

# ---- 1. wheel ----
if [[ $FROM_WORKTREE -eq 1 ]]; then
  say "copying the working tree"
  git ls-files -z --cached --others --exclude-standard | tar --null -T - -cf - | tar -xf - -C "$TMP/src"
else
  say "exporting commit $(git rev-parse --short HEAD)"
  git archive --format=tar HEAD | tar -xf - -C "$TMP/src"
fi

say "building the wheel"
if "$PY" -c "import build" 2>/dev/null; then
  nice -n 19 "$PY" -m build --wheel --outdir "$TMP/dist" "$TMP/src" >"$TMP/build.log" 2>&1 \
    || { cat "$TMP/build.log" >&2; die "wheel build failed"; }
else
  nice -n 19 "$PY" -m pip wheel --no-deps --no-build-isolation --wheel-dir "$TMP/dist" "$TMP/src" >"$TMP/build.log" 2>&1 \
    || { cat "$TMP/build.log" >&2; die "wheel build failed"; }
fi

shopt -s nullglob
built=("$TMP"/dist/*.whl)
[[ ${#built[@]} -eq 1 ]] || die "expected one wheel, got ${#built[@]}"
[[ "$(basename "${built[0]}")" == "$WHEEL_NAME" ]] \
  || die "wheel is $(basename "${built[0]}"), expected $WHEEL_NAME (check the version in pyproject.toml)"

# No audio, no model weights, no eval data inside the wheel.
bad="$("$PY" - "${built[0]}" <<'PYEOF'
import sys, zipfile
banned = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".onnx", ".bin", ".pt", ".safetensors", ".tar", ".tar.gz", ".zip")
names = zipfile.ZipFile(sys.argv[1]).namelist()
print("\n".join(n for n in names if n.lower().endswith(banned)))
PYEOF
)"
[[ -z "$bad" ]] || die "the wheel contains audio or model files: $bad"

mkdir -p "$VENDOR"
rm -f "$VENDOR"/*.whl
cp "${built[0]}" "$VENDOR/$WHEEL_NAME"
( cd "$VENDOR" && sha256sum "$WHEEL_NAME" > sunbol.txt )
say "wheel $(cut -c1-16 "$VENDOR/sunbol.txt")... -> space/vendor/"
fi

# ---- 2. JavaScript client ----
say "building the JavaScript client"
(
  cd "$ROOT/js"
  if [[ ! -x node_modules/.bin/tsc ]]; then
    npm ci --ignore-scripts --no-audit --no-fund >/dev/null
  fi
  npm run --silent build
)
rm -rf "$JS_OUT"
mkdir -p "$JS_OUT"
cp "$ROOT"/js/dist/*.js "$JS_OUT/"
say "JS client -> space/static/vendor/sunbol/"

# ---- 3. language table ----
"$PY" "$ROOT/tools/make_matrix.py"

# ---- 4. NOTICE credits from the eval manifests, when they exist ----
if [[ -f "$ROOT/tools/fill_notice.py" ]]; then
  "$PY" "$ROOT/tools/fill_notice.py"
fi

# ---- 5. demo config and the licence files that go into the image ----
"$PY" -I "$ROOT/space/space_config.py" download-args "$ROOT/space/space-config.json" >/dev/null
cp "$ROOT/space/space-config.json" "$ROOT/space/static/space-config.json"
rm -rf "$ROOT/space/legal"
mkdir -p "$ROOT/space/legal"
cp "$ROOT/NOTICE" "$ROOT/MODEL_LICENSES.md" "$ROOT/licenses/sunbol-thirdparty/SOURCES.md" \
   "$ROOT/licenses/sunbol-thirdparty/GCC-exception-3.1.txt" "$ROOT/tools/licence_gate.py" "$ROOT/tools/image_guard.sh" "$ROOT/space/legal/"
say "space-config.json -> space/static/, licence files -> space/legal/"

say "done. Upload the space/ folder to the Space; nothing was pushed or published."
