"""Speed lines for the README (report only): seconds of work per second of audio, language pinned, speed off,
timestamps off, default threads, on the natural-375 clips of one language.

Model load and the warm-up are excluded. The warm-up loads every model the measured path can load: for Hindi it
decodes a non-evaluation clip once with script="roman", so the transliterator is loaded before timing (RC-1: one
clip taking the Hinglish route loaded it inside the timed loop). The measured calls use the default script.
  (a) total work / total audio over the clips; (b) one call on the clips joined into one file.
  X = max(a, b) rounded up to 3 decimals; N = X * 60 rounded half up (minutes of work per hour of audio).

  python -m eval.xbench --lang hi --out <dir>      (and --lang en for the English line)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

from ._io import data_dir, load_audio, write_wav
from ._refs import fleurs_row, fleurs_rows

WARM_ROW = 2  # a TV-voice row: never decoded as an evaluation clip


def _hwm_kb() -> int:
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1])
    return 0


def round_x(a: float, b: float):
    X = float(Decimal(str(max(a, b))).quantize(Decimal("0.001"), rounding=ROUND_CEILING))
    N = max(1, int(Decimal(str(X * 60)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)))
    return X, N


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir")
    p.add_argument("--lang", required=True)
    p.add_argument("--out", required=True, help="folder for xbench_<lang>.json and the joined file")
    a = p.parse_args(argv)
    import sunbol

    root, out = data_dir(a.data_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tr = sunbol.Transcriber()
    warm = fleurs_row(root, a.lang, WARM_ROW)
    if warm.get("set") != "tv":
        raise SystemExit(f"row {WARM_ROW} of {a.lang} is not a TV-voice row; refusing to warm up on an eval clip")
    wres = tr.transcribe(str(root / warm["path"]), language=a.lang, speed="off", timestamps=False,
                         script="roman" if a.lang != "en" else "auto")
    loaded = {"indicconformer": tr._indic is not None, "whisper_large": tr._english is not None,
              "transliterator": tr._xlit is not None}
    if a.lang in ("hi", "kn", "ta") and not loaded["transliterator"]:
        raise SystemExit("warm-up did not load the transliterator; the timed loop could load it")
    warm_s = time.perf_counter() - t0
    rows = fleurs_rows(root, a.lang, "natural")
    per, chunks = [], []
    total_t = total_a = 0.0
    for r in rows:
        x = load_audio(root / r["path"])
        dur = len(x) / 16000
        chunks.append(x)
        t = time.perf_counter()
        tr.transcribe(str(root / r["path"]), language=a.lang, speed="off", timestamps=False)
        dt = time.perf_counter() - t
        per.append({"row": int(r["row"]), "audio_s": round(dur, 3), "work_s": round(dt, 4)})
        total_t += dt
        total_a += dur
    ra = total_t / total_a
    joined = np.concatenate(chunks).astype(np.float32)
    jp = out / f"{a.lang}_natural_joined.wav"
    write_wav(jp, joined)
    t = time.perf_counter()
    rj = tr.transcribe(str(jp), language=a.lang, speed="off", timestamps=False)
    jt = time.perf_counter() - t
    rb = jt / (len(joined) / 16000)
    X, N = round_x(ra, rb)
    import onnxruntime as ort

    res = {"lang": a.lang, "date": time.strftime("%Y-%m-%d"), "a_rtf": round(ra, 5), "a_total_work_s": round(total_t, 3),
           "a_total_audio_s": round(total_a, 3), "a_clips": len(per), "b_rtf": round(rb, 5), "b_work_s": round(jt, 3),
           "b_audio_s": round(len(joined) / 16000, 3), "b_warnings": [w["code"] for w in rj.warnings],
           "X": X, "N_minutes_per_hour": N, "warm_up_loaded": loaded,
           "warm_up_warnings": [w["code"] for w in wres.warnings],
           "cpu_model": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?"),
           "vcpus": os.cpu_count(), "onnxruntime": ort.__version__, "python": platform.python_version(),
           "peak_rss_kb_VmHWM": _hwm_kb(), "model_load_plus_warmup_s_excluded": round(warm_s, 2),
           "max_clip_work_s": max(x["work_s"] for x in per) if per else None, "per_clip": per}
    (out / f"xbench_{a.lang}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
