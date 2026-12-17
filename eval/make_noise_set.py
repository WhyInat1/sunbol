"""Build the noise suite from the fetched FLEURS clips and noise sources.

Parts (all 16 kHz mono 16-bit WAV in <data>/noise_set/, hashes in eval/data/noise_set.json):
  grid       7 categories x SNR 20/10/5/0 dB x 10 clips each of hi kn ta te bn mr
             (FLEURS natural rows 51-60) + an English subset (rows 51-55).
             Every file = 3 s noise-only lead-in + speech + 3 s noise-only tail,
             so invented words in the windows can be counted (B4.2).
  clean      the same clips with 3 s of silence before and after (the baseline
             for "increase over clean").
  noise_only 3 files per category, 30 s, no main speaker (21 files). cafe, street,
             station and fan are the 12 non-speech files used by B4.1.
  nospeech   50 clips, 60 s, nothing anyone said: 10 synthetic (silence, dither,
             white/pink/brown noise, mains hum, clicks, sweep, beeps) + 40 real
             non-voice recordings (FSD50K / MS-SNSD / DEMAND).
  reversed   10 FLEURS clips played backwards (information only).

Categories and their sources:
  cafe DEMAND PCAFETER+PRESTO; babble MS-SNSD Babble; street DEMAND STRAFFIC+SPSQUARE;
  station DEMAND PSTATION+TMETRO; fan FSD50K Mechanical_fan + MS-SNSD AirConditioner;
  neighbour MS-SNSD NeighborSpeaking; tv_music FSD50K instrumental music + a TV voice
  (FLEURS rows 1-25, same language) passed through a real room response (OpenSLR 28).
  Only tv_music is convolved with a room response.

SNR = active speech level (20 ms frames within 40 dB of the loudest) over the
RMS of the whole noise segment. The same noise segment is used at every SNR
for a given clip, so SNR rows differ only in level. Everything is seeded from
the item name (sha256), so a rebuild produces byte-identical files on the
same numpy/scipy; the manifest pins every output hash.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ._io import MANIFEST_DIR, SR, HashMismatch, Manifest, check_disk, data_dir, load_audio, log, read_json, \
    sha256_bytes, sha256_file, stable_seed, wav_bytes, write_wav
from ._refs import NOISE_LANGS, fleurs_row, fleurs_rows

CATEGORIES = ("cafe", "babble", "street", "station", "tv_music", "fan", "neighbour")
NONSPEECH_CATEGORIES = ("cafe", "street", "station", "fan")  # B4.1: 4 x 3 = 12 noise-only files
SNRS = (20, 10, 5, 0)
LEAD = 3.0
TAIL = 3.0
GRID_ROWS = tuple(range(51, 61))
EN_ROWS = tuple(range(51, 56))
NOISE_ONLY_PER_CAT = 3
NOISE_ONLY_SEC = 30.0
NOSPEECH_SEC = 60.0
TV_VOICE_REL_DB = 0.0  # TV voice level relative to the music bed
XFADE = int(0.05 * SR)
REVERSED = (("hi", 61), ("hi", 62), ("kn", 61), ("kn", 62), ("ta", 61), ("ta", 62), ("te", 61), ("te", 62),
            ("bn", 61), ("bn", 62))
CATEGORY_POOLS = {
    "cafe": [("demand", "cafe")], "babble": [("ms_snsd", "babble")], "street": [("demand", "street")],
    "station": [("demand", "station")], "fan": [("fsd50k", "fan"), ("ms_snsd", "fan")],
    "neighbour": [("ms_snsd", "neighbour")], "tv_music": [("fsd50k", "tv_music")],
}
NOSPEECH_POOLS = [("fsd50k", "nospeech"), ("ms_snsd", "nospeech"), ("demand", "nospeech")]


# ---------------------------------------------------------------- signal helpers
def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def active_level(x: np.ndarray, frame: int = int(0.02 * SR), floor_db: float = 40.0) -> float:
    """RMS over 20 ms frames whose energy is within `floor_db` of the loudest frame."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x) // frame
    if n == 0:
        return rms(x)
    e = np.mean(x[:n * frame].reshape(n, frame) ** 2, axis=1)
    if e.max() <= 0:
        return 0.0
    keep = e >= e.max() * 10 ** (-floor_db / 10)
    return float(np.sqrt(e[keep].mean()))


def loop_to(x: np.ndarray, length: int, start: int = 0) -> Tuple[np.ndarray, bool]:
    """`length` samples of x starting at `start`, looping with a short crossfade if needed."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) >= length + start:
        return x[start:start + length].copy(), False
    fade = min(XFADE, len(x) // 4)
    if len(x) - start < 2 * fade:  # too little left before the seam: start from the top instead
        start = 0
    out = x[start:].copy()
    ramp = np.linspace(0, 1, fade, dtype=np.float32) if fade else None
    while len(out) < length:
        if fade:
            out[-fade:] = out[-fade:] * (1 - ramp) + x[:fade] * ramp
            out = np.concatenate([out, x[fade:]])
        else:
            out = np.concatenate([out, x])
    return out[:length].copy(), True


def snr_gain(speech_level: float, noise_rms: float, snr_db: float) -> float:
    if noise_rms <= 0:
        raise ValueError("noise segment is silent")
    return speech_level / (noise_rms * 10 ** (snr_db / 20.0))


def mix(speech: np.ndarray, noise: np.ndarray, snr_db: float, lead: int) -> Tuple[np.ndarray, Dict[str, float]]:
    """Place speech at `lead` inside a noise bed of the same total length, at `snr_db`."""
    if lead + len(speech) > len(noise):
        raise ValueError("noise bed shorter than lead + speech")
    lvl = active_level(speech)
    g = snr_gain(lvl, rms(noise), snr_db)
    out = noise.astype(np.float64) * g
    out[lead:lead + len(speech)] += speech
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    scale = 0.99 / peak if peak > 0.99 else 1.0
    return (out * scale).astype(np.float32), {"gain": round(g, 6), "scale": round(scale, 6),
                                             "speech_level": round(lvl, 6)}


def measured_snr(mixture: np.ndarray, speech: np.ndarray, lead: int, scale: float) -> float:
    """SNR as built: active level of the (scaled) speech over RMS of mixture minus speech."""
    s = np.zeros_like(mixture, dtype=np.float64)
    s[lead:lead + len(speech)] = speech * scale
    n = mixture.astype(np.float64) - s
    return 20 * np.log10(active_level(speech * scale) / rms(n))


def convolve_rir(x: np.ndarray, rir: np.ndarray) -> np.ndarray:
    from scipy.signal import fftconvolve

    rir = np.asarray(rir, dtype=np.float64)
    k = int(np.argmax(np.abs(rir)))
    rir = rir[k:]  # align the direct path
    rir = rir / (np.sqrt(np.sum(rir ** 2)) or 1.0)
    y = fftconvolve(np.asarray(x, dtype=np.float64), rir)[:len(x)]
    r_in, r_out = rms(x), rms(y)
    return (y * (r_in / r_out if r_out > 0 else 1.0)).astype(np.float32)


# ---------------------------------------------------------------- pools
class Pools:
    """Noise sources from eval/data/noise_sources.json, loaded lazily at 16 kHz."""

    def __init__(self, root: Path, sources_manifest: Dict[str, Any]):
        self.root = Path(root)
        self.files = sources_manifest.get("files", {})
        self._cache: Dict[str, np.ndarray] = {}

    def list(self, source: str, pool: str) -> List[str]:
        return sorted(rel for rel, e in self.files.items() if e.get("source") == source and e.get("pool") == pool)

    def category(self, cat: str) -> List[str]:
        out: List[str] = []
        for src, pool in CATEGORY_POOLS[cat]:
            out += self.list(src, pool)
        return out

    def nospeech(self) -> List[str]:
        out: List[str] = []
        for src, pool in NOSPEECH_POOLS:
            out += self.list(src, pool)
        return out

    def rirs(self) -> List[str]:
        """Real room responses, without the anechoic RWCP ones (a TV is heard in a room)."""
        return [r for r in self.list("openslr28", "rir") if "_ane_" not in Path(r).name]

    def audio(self, rel: str) -> np.ndarray:
        if rel not in self._cache:
            x = load_audio(self.root / rel)
            x = x - float(np.mean(x)) if len(x) else x
            self._cache[rel] = x.astype(np.float32)
        return self._cache[rel]


def pick_segment(pools: Pools, files: Sequence[str], length: int, rng: np.random.Generator,
                 ) -> Tuple[np.ndarray, Dict[str, Any]]:
    if not files:
        raise RuntimeError("empty noise pool (run fetch_noise.py first)")
    for _ in range(8):
        rel = files[int(rng.integers(len(files)))]
        x = pools.audio(rel)
        if len(x) == 0:
            continue
        start = int(rng.integers(0, max(1, len(x) - length + 1))) if len(x) > length else int(rng.integers(len(x)))
        seg, looped = loop_to(x, length, start)
        if rms(seg) > 1e-5:
            return seg, {"source": rel, "offset_s": round(start / SR, 3), "looped": looped}
    raise RuntimeError(f"could not find a non-silent segment in {files[:3]}...")


def tv_bed(root: Path, pools: Pools, lang: str, length: int, rng: np.random.Generator,
           ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Music bed + TV voice (FLEURS rows 1-25), through a real room response."""
    music, minfo = pick_segment(pools, pools.category("tv_music"), length, rng)
    voices = fleurs_rows(root, lang, "tv")
    if not voices:
        raise RuntimeError(f"no FLEURS TV-voice rows for {lang} (run fetch_fleurs.py)")
    k = int(rng.integers(len(voices)))
    gap = int(0.3 * SR)
    voice = np.zeros(length, dtype=np.float32)
    pos, used = 0, []
    while pos < length:
        r = voices[k % len(voices)]
        v = load_audio(root / r["path"])
        end = min(length, pos + len(v))
        voice[pos:end] = v[:end - pos]
        used.append({"row": int(r["row"]), "start_s": round(pos / SR, 3), "end_s": round(end / SR, 3),
                     "complete": end - pos == len(v)})
        pos = end + gap
        k += 1
    vl = active_level(voice)
    if vl > 0:
        voice *= rms(music) * 10 ** (TV_VOICE_REL_DB / 20) / vl
    rirs = pools.rirs()
    if not rirs:
        raise RuntimeError("no room responses (run fetch_noise.py --sources openslr28)")
    rir_rel = rirs[int(rng.integers(len(rirs)))]
    bed = convolve_rir(music + voice, pools.audio(rir_rel))
    return bed, {"music": minfo, "tv_voice": {"lang": lang, "clips": used}, "rir": rir_rel}


def noise_bed(root: Path, pools: Pools, cat: str, lang: str, length: int, rng: np.random.Generator):
    if cat == "tv_music":
        return tv_bed(root, pools, lang, length, rng)
    seg, info = pick_segment(pools, pools.category(cat), length, rng)
    return seg, {"noise": info}


# ---------------------------------------------------------------- synthetic no-speech clips
def synthetic(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / SR
    db = lambda d: 10 ** (d / 20)  # noqa: E731
    if kind == "silence":
        return np.zeros(n, np.float32)
    if kind == "dither":
        x = rng.standard_normal(n) * db(-70)
    elif kind == "white":
        x = rng.standard_normal(n)
    elif kind in ("pink", "brown"):
        w = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / SR)
        f[0] = f[1]
        w = w / (np.sqrt(f) if kind == "pink" else f)
        x = np.fft.irfft(w, n)
    elif kind == "hum":
        x = sum(np.sin(2 * np.pi * 50 * h * t) / h for h in (1, 2, 3, 5))
    elif kind == "buzz":
        x = np.sign(np.sin(2 * np.pi * 100 * t)) * 0.5 + rng.standard_normal(n) * 0.05
    elif kind == "clicks":
        x = np.zeros(n)
        pos = 0
        while True:
            pos += int(rng.uniform(0.4, 2.0) * SR)
            if pos >= n - 50:
                break
            x[pos:pos + 40] = np.hanning(40) * rng.choice([-1, 1])
    elif kind == "sweep":
        f0, f1 = 100.0, 4000.0
        x = np.sin(2 * np.pi * f0 * (len(t) / SR) / np.log(f1 / f0) * (np.exp(t / t[-1] * np.log(f1 / f0)) - 1))
    elif kind == "beeps":
        x = np.sin(2 * np.pi * 1000 * t) * ((t % 1.0) < 0.25)
    else:
        raise ValueError(kind)
    x = np.asarray(x, dtype=np.float64)
    if kind != "dither":
        x = x / (rms(x) or 1) * db(-30)
    return x.astype(np.float32)


SYNTHETIC_KINDS = ("silence", "dither", "white", "pink", "brown", "hum", "buzz", "clicks", "sweep", "beeps")


# ---------------------------------------------------------------- build
class Builder:
    def __init__(self, root: Path, manifest: Manifest, sources: Dict[str, Any], *, langs: Sequence[str],
                 en_rows: Sequence[int] = EN_ROWS, rows: Sequence[int] = GRID_ROWS, check_only: bool = False):
        self.root = Path(root)
        self.m = manifest
        self.pools = Pools(root, sources)
        self.langs = list(langs)
        self.rows = list(rows)
        self.en_rows = list(en_rows)
        self.check_only = check_only
        self.written = 0
        self.skipped = 0
        self.mismatched: List[str] = []

    def _emit(self, rel: str, x: np.ndarray, info: Dict[str, Any]) -> None:
        path = self.root / rel
        pin = self.m.pinned(rel)
        if self.check_only:
            if pin is None or sha256_bytes(wav_bytes(x)) != pin:
                self.mismatched.append(rel)
            else:
                self.skipped += 1
            return
        if pin and path.is_file() and sha256_file(path) == pin:
            self.m.files[rel].update(info)
            self.skipped += 1
            return
        check_disk(self.root, len(x) * 2 + 44)
        sha = write_wav(path, x)
        try:
            self.m.record(rel, sha, len(x) * 2 + 44, **info)
        except HashMismatch:
            self.mismatched.append(rel)
            log(f"NOT DETERMINISTIC: {rel} differs from its pinned hash")
            return
        self.written += 1

    def clips(self) -> List[Tuple[str, int]]:
        out = [(lg, r) for lg in self.langs for r in self.rows]
        if self.en_rows:
            out += [("en", r) for r in self.en_rows]
        return out

    def build_grid(self, categories: Sequence[str] = CATEGORIES, snrs: Sequence[int] = SNRS) -> None:
        lead, tail = int(LEAD * SR), int(TAIL * SR)
        for lang, row in self.clips():
            meta = fleurs_row(self.root, lang, row)
            speech = load_audio(self.root / meta["path"])
            total = lead + len(speech) + tail
            base = {"lang": lang, "row": row, "ref": meta["path"], "speech_start": LEAD,
                    "speech_end": round(LEAD + len(speech) / SR, 4), "duration": round(total / SR, 4)}
            clean = np.zeros(total, np.float32)
            clean[lead:lead + len(speech)] = speech
            self._emit(f"noise_set/clean/{lang}_{row:03d}.wav", clean, dict(base, part="clean", category="clean"))
            for cat in categories:
                seed = stable_seed("grid", cat, lang, row)
                bed, binfo = noise_bed(self.root, self.pools, cat, lang, total, np.random.default_rng(seed))
                for snr in snrs:
                    x, g = mix(speech, bed, snr, lead)
                    info = dict(base, part="grid", category=cat, snr=snr, seed=seed, **binfo, **g)
                    self._emit(f"noise_set/grid/{cat}/{snr:02d}dB/{lang}_{row:03d}.wav", x, info)

    def build_noise_only(self, categories: Sequence[str] = CATEGORIES, per_cat: int = NOISE_ONLY_PER_CAT,
                         seconds: float = NOISE_ONLY_SEC) -> None:
        n = int(seconds * SR)
        for cat in categories:
            for k in range(1, per_cat + 1):
                seed = stable_seed("noise_only", cat, k)
                rng = np.random.default_rng(seed)
                lang = NOISE_LANGS[(k - 1) % len(NOISE_LANGS)]
                bed, binfo = noise_bed(self.root, self.pools, cat, lang, n, rng)
                x = bed / (rms(bed) or 1) * 10 ** (-26 / 20)
                x = np.clip(x, -0.99, 0.99).astype(np.float32)
                self._emit(f"noise_set/noise_only/{cat}_{k}.wav", x,
                           dict(part="noise_only", category=cat, k=k, seed=seed, duration=seconds,
                                nonspeech=cat in NONSPEECH_CATEGORIES, **binfo))

    def build_nospeech(self, n_synth: int = 10, n_real: int = 40, seconds: float = NOSPEECH_SEC) -> None:
        n = int(seconds * SR)
        for i, kind in enumerate(SYNTHETIC_KINDS[:n_synth], start=1):
            seed = stable_seed("nospeech", "synthetic", kind)
            x = synthetic(kind, n, np.random.default_rng(seed))
            self._emit(f"noise_set/nospeech/{i:02d}_synthetic_{kind}.wav", x,
                       dict(part="nospeech", category="synthetic", kind=kind, seed=seed, duration=seconds))
        files = self.pools.nospeech()
        if not files and n_real:
            raise RuntimeError("no no-speech noise files (run fetch_noise.py)")
        order = list(files)
        np.random.default_rng(stable_seed("nospeech", "order")).shuffle(order)
        for j in range(n_real):
            rel = order[j % len(order)]
            seed = stable_seed("nospeech", "real", j)
            rng = np.random.default_rng(seed)
            x = self.pools.audio(rel)
            start = int(rng.integers(0, max(1, len(x) - n + 1))) if len(x) > n else 0
            seg, looped = loop_to(x, n, start)
            level = -12.0 if j in (7, 23) else float(rng.uniform(-35, -20))
            seg = np.clip(seg / (rms(seg) or 1) * 10 ** (level / 20), -0.99, 0.99).astype(np.float32)
            idx = n_synth + j + 1
            self._emit(f"noise_set/nospeech/{idx:02d}_{Path(rel).stem}.wav", seg,
                       dict(part="nospeech", category="real", source=rel, offset_s=round(start / SR, 3),
                            looped=looped, level_dbfs=round(level, 2), seed=seed, duration=seconds))

    def build_reversed(self, items: Sequence[Tuple[str, int]] = REVERSED) -> None:
        for lang, row in items:
            meta = fleurs_row(self.root, lang, row)
            x = load_audio(self.root / meta["path"])[::-1].copy()
            self._emit(f"noise_set/reversed/{lang}_{row:03d}.wav", x,
                       dict(part="reversed", category="reversed", lang=lang, row=row, ref=meta["path"],
                            duration=round(len(x) / SR, 4)))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir")
    p.add_argument("--parts", default="grid,noise_only,nospeech,reversed",
                   help="comma list of grid (includes clean), noise_only, nospeech, reversed")
    p.add_argument("--langs", default=",".join(NOISE_LANGS))
    p.add_argument("--en-clips", type=int, default=len(EN_ROWS))
    p.add_argument("--clips", type=int, default=len(GRID_ROWS))
    p.add_argument("--categories", default=",".join(CATEGORIES), help="subset of categories to build")
    p.add_argument("--check", action="store_true", help="rebuild in memory and compare with pinned hashes only")
    p.add_argument("--manifest", default=str(MANIFEST_DIR / "noise_set.json"))
    p.add_argument("--sources", default=str(MANIFEST_DIR / "noise_sources.json"))
    a = p.parse_args(argv)
    root = data_dir(a.data_dir)
    sources = read_json(Path(a.sources), {})
    m = Manifest(Path(a.manifest), "noise_set")
    m.doc["params"] = {"categories": list(CATEGORIES), "snrs": list(SNRS), "lead_s": LEAD, "tail_s": TAIL,
                       "rows": f"FLEURS natural rows {GRID_ROWS[0]}-{GRID_ROWS[0] + a.clips - 1}",
                       "en_rows": f"{EN_ROWS[0]}-{EN_ROWS[0] + a.en_clips - 1}" if a.en_clips else "none",
                       "langs": a.langs, "tv_voice_rel_db": TV_VOICE_REL_DB, "numpy": np.__version__,
                       "snr_definition": "active speech level (20 ms frames within 40 dB of max) / noise RMS",
                       "rir": "tv_music only"}
    b = Builder(root, m, sources, langs=[x for x in a.langs.split(",") if x],
                rows=GRID_ROWS[:a.clips], en_rows=EN_ROWS[:a.en_clips], check_only=a.check)
    parts = [x for x in a.parts.split(",") if x]
    cats = [x for x in a.categories.split(",") if x]
    bad = set(cats) - set(CATEGORIES)
    if bad:
        raise SystemExit(f"unknown categories {sorted(bad)}")
    if "grid" in parts:
        b.build_grid(categories=cats)
    if "noise_only" in parts:
        b.build_noise_only(categories=cats)
    if "nospeech" in parts:
        b.build_nospeech()
    if "reversed" in parts:
        b.build_reversed()
    if not a.check:
        m.save()
    log(f"noise set: {b.written} written, {b.skipped} already pinned and identical, {len(b.mismatched)} mismatched")
    counts: Dict[str, int] = {}
    for e in m.files.values():
        counts[e.get("part", "?")] = counts.get(e.get("part", "?"), 0) + 1
    print(json.dumps({"counts": counts, "mismatched": b.mismatched[:20]}, indent=1))
    return 1 if b.mismatched else 0


if __name__ == "__main__":
    sys.exit(main())
