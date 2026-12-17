"""Sunbol evaluation harness (not shipped in the wheel).

Data never lives in git. It lives in a data folder: $SUNBOL_DATA, or by
default a folder called ``sunbol-data`` next to the repository. Manifests
with sha256 pins live in ``eval/data/*.json`` and are committed.

Order of a full regression (one model process at a time, under the guard):

  python -m eval.fetch_fleurs; python -m eval.fetch_kathbath
  python -m eval.fetch_noise; python -m eval.fetch_mucs
  python -m eval.make_noise_set
  G="python -m eval.guard --mem-gb 6 --minutes 90 --done <logs>/<name>.done --"
  $G python -m eval.run_natural          # FLEURS 375, pinned
  $G python -m eval.run_noise_real       # grid, noise-only, clean, Kathbath; pinned + auto
  $G python -m eval.run_noise            # 50 no-speech + 10 reversed
  $G python -m eval.run_mucs             # MUCS-64, native + pinned
  $G python -m eval.run_edge_jitter      # B5.1, report only
  $G python -m eval.run_speed_given      # oracle speed arm, report only
  python -m eval.noise_tables --md reports/noise-results.md --json <data>/summary.json
  python -m eval.gates --summary <data>/summary.json

Runs resume after a kill or a --max-minutes stop; rerun the same command.
"""
import os as _os

# onnxruntime has built-in usage telemetry that only this variable, set before
# onnxruntime is imported, switches off (legal ruling L34). Every eval
# module is inside this package, so this runs before any of them can load it.
_os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
