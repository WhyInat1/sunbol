#!/bin/sh
# Start the Sunbol demo Space: the Sunbol server on loopback, then the public front door.
# Uses only official model sources: development mirrors stay off here.
set -eu

unset SUNBOL_ALLOW_DEV_MIRRORS
# onnxruntime telemetry off before anything can load it.
export ORT_DISABLE_TELEMETRY=1
export SUNBOL_HOME="${SUNBOL_HOME:-$HOME/.cache/sunbol}"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 DO_NOT_TRACK=1
mkdir -p "$SUNBOL_HOME"

# A fresh key on every start. Only this script and the front door know it.
SUNBOL_API_KEY="$(python -I -c 'import secrets; print(secrets.token_urlsafe(32))')"
export SUNBOL_API_KEY

# What the demo offers comes from one file, space-config.json.
# One-time model download for exactly that set (the only step that goes online).
# If it fails the server still starts and explains which model is missing.
# shellcheck disable=SC2046
set -- $(python -I /app/space_config.py download-args /app/space-config.json)
sunbol download "$@" || echo "sunbol space: model download failed; the server will report what is missing" >&2

# From here on, nothing is downloaded.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SUNBOL_OFFLINE=1 \
  sunbol serve --host 127.0.0.1 --port 8000 &

# Hugging Face's front proxy is the one trusted proxy: it appends the visitor's address.
exec python -I /app/proxy.py --host 0.0.0.0 --port 7860 --backend http://127.0.0.1:8000 --trusted-proxies 1
