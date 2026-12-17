"""Fetch the noise sources for the noise suite. Nothing here is redistributed;
audio stays in the data folder (noise/...), hashes in eval/data/noise_sources.json,
and the per-clip credit list for NOTICE in eval/data/noise_credits.txt.

Sources (licence recorded as each source states it at fetch time):
  fsd50k    Zenodo 4060432 eval set. Only CC0 and CC BY clips (it also has
            non-commercial ones, which are never selected). Pools: tv_music
            (instrumental music), fan (Mechanical_fan), nospeech (non-voice
            classes). Default (security rule: verify before extracting): download both
            parts of the split eval ZIP (6.3 GB), check Zenodo's md5 first, read
            the selected members, delete the parts. --fsd-range instead reads
            single members with HTTP range requests, checked only against the
            ZIP's CRC-32 and size (no archive-level checksum; not the default).
  ms_snsd   microsoft/MS-SNSD at a pinned commit, noise folders only
            (Freesound CC0 per its README). Per-file raw downloads, never a clone.
  demand    Zenodo 1227121, <ENV>_16k.zip, md5-checked, channel 1 kept.
  openslr28 rirs_noises.zip (Apache-2.0), md5-checked; real room impulse
            responses (used only for tv_music) and isotropic room noises
            (fetched, not mixed).
"""
from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ._fetch import base_parser, report_sizes, resolve_root, safe_basename, safe_member
from ._io import MANIFEST_DIR, Manifest, atomic_write_text, check_disk, log, read_wav_bytes, store_verified
from ._net import FetchError, MultiPartSource, RangeSource, RemoteZip, _request, download, download_mirrors, \
    fetch_bytes, retry

# ---------------------------------------------------------------- FSD50K
FSD_RECORD = "4060432"
VOICE_LABELS = {
    "Human_voice", "Speech", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
    "Child_speech_and_kid_speaking", "Conversation", "Speech_synthesizer", "Singing", "Male_singing",
    "Female_singing", "Chatter", "Crowd", "Whispering", "Laughter", "Giggle", "Chuckle_and_chortle",
    "Screaming", "Shout", "Yell", "Cheering", "Applause", "Human_group_actions", "Choir", "Child_singing",
    "Breathing", "Cough", "Sneeze", "Sigh", "Gasp", "Burping_and_eructation", "Run", "Television", "Radio",
}
FSD_POOLS: Dict[str, Dict[str, Any]] = {
    # pool: (labels any-of, min seconds, how many)
    "tv_music": {"any": ["Music", "Musical_instrument"], "min_s": 8.0, "n": 30},
    "fan": {"any": ["Mechanical_fan"], "min_s": 3.0, "n": 20},
}
FSD_NOSPEECH_CLASSES = ["Rain", "Wind", "Engine", "Traffic_noise_and_roadway_noise", "Dishes_and_pots_and_pans",
                        "Computer_keyboard", "Water_tap_and_faucet", "Bird", "Drill", "Car_passing_by"]
FSD_NOSPEECH_PER_CLASS = 5
OK_LICENCES = {  # the only clip licences ever selected (legal ruling L05)
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0",
    "http://creativecommons.org/licenses/by/3.0/": "CC BY 3.0",
    "http://creativecommons.org/licenses/by/4.0/": "CC BY 4.0",
}
SPDX = {"CC0": "CC0-1.0", "CC BY 3.0": "CC-BY-3.0", "CC BY 4.0": "CC-BY-4.0"}
ALLOWED_SPDX = frozenset(SPDX.values())


def licence_short(url: str) -> Optional[str]:
    u = (url or "").strip().replace("https://", "http://")
    if not u.endswith("/"):
        u += "/"
    return OK_LICENCES.get(u)


def fsd_select(info: Dict[str, Dict[str, Any]], labels: Dict[str, List[str]], seconds: Dict[str, float],
               pools: Optional[Dict[str, Dict[str, Any]]] = None,
               nospeech_classes: Sequence[str] = FSD_NOSPEECH_CLASSES,
               per_class: int = FSD_NOSPEECH_PER_CLASS) -> List[Dict[str, Any]]:
    """Deterministic selection: ascending numeric clip id, CC0/CC BY only, no voice labels.

    A clip is used in at most one pool.
    """
    pools = pools or FSD_POOLS
    ids = sorted((k for k in info if k in labels and k in seconds), key=lambda s: int(s))
    used, out = set(), []

    def ok(fid: str, min_s: float) -> bool:
        return (fid not in used and licence_short(info[fid].get("license", "")) is not None
                and not (set(labels[fid]) & VOICE_LABELS) and seconds[fid] >= min_s)

    for pool, rule in pools.items():
        got = 0
        for fid in ids:
            if got >= rule["n"]:
                break
            if ok(fid, rule["min_s"]) and set(labels[fid]) & set(rule["any"]):
                used.add(fid)
                got += 1
                out.append(_fsd_entry(fid, pool, info[fid], labels[fid], seconds[fid]))
    for cls in nospeech_classes:
        got = 0
        for fid in ids:
            if got >= per_class:
                break
            if ok(fid, 4.0) and cls in labels[fid] and "Music" not in labels[fid]:
                used.add(fid)
                got += 1
                out.append(_fsd_entry(fid, "nospeech", info[fid], labels[fid], seconds[fid], cls))
    return out


def _fsd_entry(fid, pool, inf, labs, secs, cls=None):
    return {"id": fid, "pool": pool, "class": cls, "labels": labs, "seconds": round(secs, 2),
            "licence": licence_short(inf.get("license", "")), "licence_url": inf.get("license"),
            "licence_spdx": SPDX.get(licence_short(inf.get("license", "")) or ""),
            "title": inf.get("title", ""), "uploader": inf.get("uploader", ""),
            "url": f"https://freesound.org/s/{fid}/"}


def fsd_credit(e: Dict[str, Any]) -> str:
    lic = f'{e["licence"]} ({e["licence_url"]})' if e.get("licence_url") else e["licence"]
    return f'"{e["title"]}" by {e["uploader"]} ({e["url"]}), {lic}, FSD50K (Fonseca et al., 2022)'


def _zenodo_files(record: str) -> Tuple[Dict[str, Dict[str, Any]], str]:
    d = json.loads(fetch_bytes(f"https://zenodo.org/api/records/{record}"))
    lic = (d.get("metadata", {}).get("license") or {}).get("id", "unknown")
    files = {f["key"]: {"size": f["size"], "md5": f["checksum"].split(":", 1)[-1],
                        "url": f["links"]["self"]} for f in d["files"]}
    return files, lic


def _local_reader(path: Path) -> RangeSource:
    size = path.stat().st_size
    fh = open(path, "rb")

    def rd(off: int, n: int) -> bytes:
        fh.seek(off)
        return fh.read(n)
    return RangeSource(str(path), size=size, reader=rd)


def fetch_fsd50k(root: Path, m: Manifest, *, full: bool = False) -> int:
    files, lic = _zenodo_files(FSD_RECORD)
    tmp = root / "_tmp" / "fsd50k"
    tmp.mkdir(parents=True, exist_ok=True)
    meta: Dict[str, bytes] = {}
    for key, member_suffix in (("FSD50K.metadata.zip", "eval_clips_info_FSD50K.json"),
                               ("FSD50K.ground_truth.zip", "eval.csv")):
        f = files[key]
        dest = tmp / key
        download(f["url"], dest, md5=f["md5"], size=f["size"])
        with zipfile.ZipFile(dest) as z:
            names = [n for n in z.namelist() if n.endswith(member_suffix) and safe_member(n)]
            if len(names) != 1:
                raise FetchError(f"{key}: expected one {member_suffix}, found {names}")
            meta[member_suffix] = z.read(names[0])
        store_verified(m, root, f"noise/fsd50k/meta/{member_suffix}", meta[member_suffix], source="fsd50k",
                       kind="meta", zenodo_md5_of_zip=f["md5"])
        dest.unlink()
    info = json.loads(meta["eval_clips_info_FSD50K.json"])
    labels = {}
    for row in csv.DictReader(io.StringIO(meta["eval.csv"].decode("utf-8"))):
        labels[str(row["fname"])] = row["labels"].split(",")
    parts = [files["FSD50K.eval_audio.z01"], files["FSD50K.eval_audio.zip"]]
    if full:
        srcs = []
        for key in ("FSD50K.eval_audio.z01", "FSD50K.eval_audio.zip"):
            f = files[key]
            check_disk(tmp, f["size"])
            download(f["url"], tmp / key, md5=f["md5"], size=f["size"])
            srcs.append(_local_reader(tmp / key))
        mode = "full archive, Zenodo md5 checked before reading"
    else:
        srcs = [RangeSource(p["url"], size=p["size"]) for p in parts]
        mode = "HTTP range reads of single members, ZIP CRC-32 + size checked (archive never stored)"
    rz = RemoteZip(MultiPartSource(srcs))
    seconds = {}
    for name, e in rz.entries.items():
        if name.endswith(".wav"):
            seconds[name.rsplit("/", 1)[-1][:-4]] = max(0, e.size - 44) / (44100 * 2)
    chosen = fsd_select(info, labels, seconds)
    log(f"fsd50k: selected {len(chosen)} clips "
        f"({sum(1 for c in chosen if c['licence'] == 'CC0')} CC0, "
        f"{sum(1 for c in chosen if c['licence'] != 'CC0')} CC BY)")
    total = 0
    by_name = {n.rsplit("/", 1)[-1]: n for n in rz.entries}
    mismatched, rechecked = [], 0
    for c in chosen:
        rel = f"noise/fsd50k/{c['id']}.wav"
        if m.verify_file(root, rel) and not full:
            m.files[rel].update(c)
            continue
        name = by_name[f"{c['id']}.wav"]
        if not safe_member(name):
            raise FetchError(f"unsafe member {name}")
        data = rz.read(name)
        read_wav_bytes(data)
        if full and m.pinned(rel):
            rechecked += 1  # clip pinned earlier (e.g. by a range fetch): prove it matches the md5-checked archive
        if store_verified(m, root, rel, data, source="fsd50k", **c):
            total += len(data)
        else:
            mismatched.append(rel)
    if mismatched:
        raise FetchError(f"{len(mismatched)} FSD50K clips differ from their pins: {mismatched[:3]}")
    if full:
        m.doc.setdefault("sources", {}).setdefault("fsd50k", {})["archive_verified"] = {
            "md5_checked": True, "clips_rechecked_against_archive": rechecked}
    if full:
        for key in ("FSD50K.eval_audio.z01", "FSD50K.eval_audio.zip"):
            (tmp / key).unlink(missing_ok=True)
    prev = m.doc.setdefault("sources", {}).get("fsd50k", {})
    m.doc["sources"]["fsd50k"] = {
        "archive_verified": prev.get("archive_verified") if not full else
        m.doc["sources"].get("fsd50k", {}).get("archive_verified"),
        "record": f"https://zenodo.org/records/{FSD_RECORD}", "record_licence_field": lic,
        "licence": "only CC0 and CC BY clips (each clip's licence version is listed below)",
        "compilation_licence": "CC BY 4.0", "mode": mode,
        "credit": "FSD50K (Fonseca, Favory, Pons, Font, Serra, 2022), https://doi.org/10.5281/zenodo.4060432"}
    return total


# ---------------------------------------------------------------- MS-SNSD
MSSNSD_COMMIT = "fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742"
MSSNSD_RAW = f"https://raw.githubusercontent.com/microsoft/MS-SNSD/{MSSNSD_COMMIT}/"
MSSNSD_POOLS = {  # pool -> (folder, prefix) list; only non-DEMAND, Freesound-sourced noise types
    "babble": [("noise_test", "Babble"), ("noise_train", "Babble")],
    "fan": [("noise_test", "AirConditioner"), ("noise_train", "AirConditioner")],
    "neighbour": [("noise_test", "Neighbor"), ("noise_train", "NeighborSpeaking")],
    "nospeech": [("noise_test", "Typing"), ("noise_test", "CopyMachine"), ("noise_test", "VacuumCleaner"),
                 ("noise_train", "WasherDryer")],
}
MSSNSD_MAX_PER_PREFIX = 12


def _exists(url: str) -> bool:
    import urllib.error

    def go():
        try:
            with _request(url, method="HEAD") as r:
                return r.status == 200
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            raise
    return retry(go, f"HEAD {url}")


def fetch_ms_snsd(root: Path, m: Manifest, exists: Callable[[str], bool] = _exists,
                  get: Callable[[str], bytes] = fetch_bytes) -> int:
    total = 0
    for pool, items in MSSNSD_POOLS.items():
        for folder, prefix in items:
            misses, i, got = 0, 0, 0
            while misses < 2 and got < MSSNSD_MAX_PER_PREFIX and i < 200:
                i += 1
                name = f"{prefix}_{i}.wav"
                rel = f"noise/ms_snsd/{folder}/{name}"
                if m.verify_file(root, rel):
                    got += 1
                    misses = 0
                    continue
                url = MSSNSD_RAW + f"{folder}/{name}"
                if not exists(url):
                    misses += 1
                    continue
                misses = 0
                data = get(url)
                x, sr = read_wav_bytes(data)
                if store_verified(m, root, rel, data, source="ms_snsd", pool=pool, prefix=prefix,
                                  seconds=round(len(x) / sr, 2), sr=sr, url=url):
                    total += len(data)
                    got += 1
    m.doc.setdefault("sources", {})["ms_snsd"] = {
        "repo": "https://github.com/microsoft/MS-SNSD", "commit": MSSNSD_COMMIT,
        "licence": "noise clips from Freesound, CC0 (per the MS-SNSD README); repository code MIT",
        "selection_basis": "noise types MS-SNSD's README attributes to Freesound (CC0); the README does not map "
                           "files to sources, so selection is by noise type; DEMAND-named types excluded",
        "credit": "MS-SNSD (Reddy, Gopal, Cutler, Beyrami, Cheng, Dubey, Matusevych, Aichner, Aazami, Braun, "
                  "Rana, Srinivasan, Gehrke, 2019), https://github.com/microsoft/MS-SNSD"}
    return total


# ---------------------------------------------------------------- DEMAND
DEMAND_RECORD = "1227121"
DEMAND_ENVS = {"PCAFETER": "cafe", "PRESTO": "cafe", "STRAFFIC": "street", "SPSQUARE": "street",
               "PSTATION": "station", "TMETRO": "station", "NRIVER": "nospeech", "NFIELD": "nospeech",
               "DWASHING": "nospeech", "TCAR": "nospeech"}


def fetch_demand(root: Path, m: Manifest, envs: Optional[Iterable[str]] = None) -> int:
    files, lic = _zenodo_files(DEMAND_RECORD)
    tmp = root / "_tmp" / "demand"
    tmp.mkdir(parents=True, exist_ok=True)
    total = 0
    for env in envs or DEMAND_ENVS:
        rel = f"noise/demand/{env}_ch01.wav"
        if m.verify_file(root, rel):
            continue
        key = f"{env}_16k.zip"
        f = files[key]
        dest = tmp / key
        log(f"demand: downloading {key} ({f['size'] / 1e6:.0f} MB)")
        download(f["url"], dest, md5=f["md5"], size=f["size"])
        try:
            with zipfile.ZipFile(dest) as z:
                names = [n for n in z.namelist() if n.lower().endswith("ch01.wav") and safe_member(n)]
                if len(names) != 1:
                    raise FetchError(f"{key}: expected one ch01.wav, got {names}")
                data = z.read(names[0])
            x, sr = read_wav_bytes(data)
            if store_verified(m, root, rel, data, source="demand", pool=DEMAND_ENVS[env], env=env,
                              seconds=round(len(x) / sr, 2), sr=sr, zip_md5=f["md5"]):
                total += len(data)
        finally:
            dest.unlink(missing_ok=True)
    m.doc.setdefault("sources", {})["demand"] = {
        "record": f"https://zenodo.org/records/{DEMAND_RECORD}",
        "licence": "CC-BY-SA-3.0 (stricter of the two statements on the record; legal ruling L02)",
        "licence_statements": [f"{lic.upper()} (rights field)", "CC-BY-SA-3.0 (description)"],
        "applied": "CC-BY-SA-3.0",
        "credit": "DEMAND (Thiemann, Ito, Vincent, 2013), https://doi.org/10.5281/zenodo.1227121"}
    return total


# ---------------------------------------------------------------- OpenSLR 28
SLR28_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"
SLR28_MIRRORS = ("https://openslr.elda.org/resources/28/rirs_noises.zip", SLR28_URL)
SLR28_MD5 = "e6f48e257286e05de56413b4779d8ffb"
SLR28_N_RIR = 12
SLR28_N_NOISE = 6


def slr28_select(names: Sequence[str], n_rir: int = SLR28_N_RIR, n_noise: int = SLR28_N_NOISE):
    real = sorted(n for n in names if "/real_rirs_isotropic_noises/" in n and n.endswith(".wav"))
    rirs = [n for n in real if "_rir_" in n.rsplit("/", 1)[-1]]
    noises = [n for n in real if "_noise_" in n.rsplit("/", 1)[-1]]

    def spread(xs, k):
        if len(xs) <= k:
            return list(xs)
        return [xs[int(i * len(xs) / k)] for i in range(k)]
    return spread(rirs, n_rir), spread(noises, n_noise)


def fetch_openslr28(root: Path, m: Manifest) -> int:
    md5_list = ""
    for base in ("https://openslr.elda.org", "https://www.openslr.org"):
        try:
            md5_list = fetch_bytes(f"{base}/resources/28/checksum.md5").decode()
            break
        except FetchError as e:
            log(f"checksum list not reachable at {base}: {e}")
    if SLR28_MD5 not in md5_list:
        raise FetchError("OpenSLR 28 checksum.md5 no longer lists the pinned md5")
    tmp = root / "_tmp" / "openslr28"
    tmp.mkdir(parents=True, exist_ok=True)
    dest = tmp / "rirs_noises.zip"
    total = 0
    rirs_noises_needed = True
    if all(m.verify_file(root, rel) for rel, e in m.files.items() if e.get("source") == "openslr28") and \
            any(e.get("source") == "openslr28" for e in m.files.values()):
        rirs_noises_needed = False
    if rirs_noises_needed:
        log("openslr28: downloading rirs_noises.zip (1.3 GB)")
        download_mirrors(SLR28_MIRRORS, dest, md5=SLR28_MD5)
        try:
            with zipfile.ZipFile(dest) as z:
                rirs, noises = slr28_select(z.namelist())
                for kind, names in (("rir", rirs), ("room_noise", noises)):
                    for n in names:
                        if not safe_member(n):
                            continue
                        data = z.read(n)
                        x, sr = read_wav_bytes(data)
                        rel = f"noise/openslr28/{kind}/{safe_basename(n)}"
                        if store_verified(m, root, rel, data, source="openslr28", pool=kind, member=n,
                                          seconds=round(len(x) / sr, 3), sr=sr):
                            total += len(data)
        finally:
            dest.unlink(missing_ok=True)
    m.doc.setdefault("sources", {})["openslr28"] = {
        "url": SLR28_URL, "mirrors": list(SLR28_MIRRORS), "md5": SLR28_MD5, "licence": "Apache-2.0",
        "credit": "OpenSLR 28 Room Impulse Response and Noise Database (Ko, Peddinti, Povey, Seltzer, Khudanpur, "
                  "2017); real room responses used: RWCP and REVERB 2014 (the database also holds Aachen AIR); "
                  "isotropic room noises fetched, not mixed"}
    return total


# ---------------------------------------------------------------- credits
def write_credits(m: Manifest, path: Path) -> int:
    bad = [rel for rel, e in m.files.items() if e.get("source") == "fsd50k" and e.get("licence")
           and SPDX.get(e["licence"]) not in ALLOWED_SPDX]
    if bad:
        raise FetchError(f"FSD50K clips outside {sorted(ALLOWED_SPDX)}: {bad[:3]}")
    fsd = sorted((e for e in m.files.values() if e.get("source") == "fsd50k" and e.get("licence")),
                 key=lambda e: int(e["id"]))
    by = [e for e in fsd if e["licence"] != "CC0"]
    cc0 = [e for e in fsd if e["licence"] == "CC0"]
    src = m.doc.get("sources", {})
    lines = ["Noise sources used by the Sunbol evaluation (audio not redistributed).", ""]
    for k in ("fsd50k", "ms_snsd", "demand", "openslr28"):
        if k in src:
            lines.append(f"- {src[k]['credit']}; licence: {src[k]['licence']}")
    lines += ["", f"FSD50K clips under CC BY ({len(by)}), each credited with its exact licence version:"]
    lines += [f"  {fsd_credit(e)}" for e in by]
    lines += ["", f"FSD50K clips under CC0 ({len(cc0)}), listed for reference:"]
    lines += [f"  {fsd_credit(e)}" for e in cc0]
    atomic_write_text(path, "\n".join(lines) + "\n")
    return len(by)


SOURCES = {"fsd50k": fetch_fsd50k, "ms_snsd": fetch_ms_snsd, "demand": fetch_demand, "openslr28": fetch_openslr28}


def main(argv=None) -> int:
    p = base_parser(__doc__.split("\n")[0])
    p.add_argument("--sources", default="ms_snsd,demand,openslr28,fsd50k")
    p.add_argument("--fsd-range", action="store_true",
                   help="read FSD50K members by HTTP range (no archive md5 check; not the security default)")
    a = p.parse_args(argv)
    root = resolve_root(a)
    m = Manifest(Path(a.manifest or MANIFEST_DIR / "noise_sources.json"), "noise_sources")
    if a.verify_only:
        res = m.verify_all(root)
        print(json.dumps({k: len(v) for k, v in res.items()}))
        return 0 if not res["bad"] and not res["missing"] else 1
    names = [s for s in a.sources.split(",") if s]
    if a.dry_run:
        print("would fetch:", names)
        return 0
    sizes, failed = {}, []
    for s in names:
        try:
            if s == "fsd50k":
                sizes[s] = fetch_fsd50k(root, m, full=not a.fsd_range)
            else:
                sizes[s] = SOURCES[s](root, m)
            log(f"{s}: done ({sizes[s] / 1e6:.1f} MB new)")
        except Exception as e:
            failed.append(s)
            log(f"{s}: FAILED {type(e).__name__}: {e}")
        m.save()
    n_by = write_credits(m, MANIFEST_DIR / "noise_credits.txt")
    log(f"credit list written ({n_by} CC BY clips)")
    report_sizes(root, sizes)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
