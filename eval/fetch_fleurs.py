"""Fetch the FLEURS test clips Sunbol is evaluated on (CC-BY-4.0, Conneau et al., 2022).

For each of 15 languages: rows 51-75 of test.tsv (the natural set, 375 clips)
and rows 1-25 (the TV voice used inside the tv_music noise). Rows are 1-based
in the file's own order at the pinned revision.

Per language: download test.tsv and audio/test.tar.gz from the pinned
Hugging Face revision, check the archive's sha256 against the Hub's LFS
hash (and the manifest pin), read only the 50 wanted clips out of it, then
delete the archive. Each clip's sha256 is pinned in eval/data/fleurs.json.
Re-running skips clips already present with the right hash.

Data folder layout: fleurs/<lang>/<file>.wav and fleurs/<lang>/meta.jsonl
(meta holds the reference text; it stays in the data folder, not in git).

Development data (never scored in any evaluation; RC-1 ruling D2, F2, F7):
  --split validation --rows 1-10     dev.tsv rows (default 1-10) and their clips, into
                                     fleurs_val/<lang>/, pinned in eval/data/fleurs_validation.json
  --split train --text-only          train.tsv only (reference text, no audio): fleurs_train/<lang>/text.jsonl
  --split validation --text-only     dev.tsv text only: fleurs_val/<lang>/text.jsonl
The test split and its manifest are never touched by these options.
"""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from ._fetch import base_parser, read_tar_members, report_sizes, resolve_root, safe_basename
from ._io import MANIFEST_DIR, Manifest, atomic_write_text, check_disk, log, read_wav_bytes, store_verified
from ._net import FetchError, download, fetch_bytes

REPO = "google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LANGS = {"as": "as_in", "bn": "bn_in", "en": "en_us", "gu": "gu_in", "hi": "hi_in", "kn": "kn_in", "ml": "ml_in",
         "mr": "mr_in", "ne": "ne_np", "or": "or_in", "pa": "pa_in", "sd": "sd_in", "ta": "ta_in", "te": "te_in",
         "ur": "ur_pk"}
NATURAL_ROWS = range(51, 76)
TV_ROWS = range(1, 26)
# split -> (TSV file, audio archive, data-folder prefix, default manifest name)
SPLITS = {"test": ("test.tsv", "test.tar.gz", "fleurs", "fleurs"),
          "validation": ("dev.tsv", "dev.tar.gz", "fleurs_val", "fleurs_validation"),
          "train": ("train.tsv", "train.tar.gz", "fleurs_train", "fleurs_train")}
LICENCE = "CC-BY-4.0"
CREDIT = ("FLEURS (Conneau, Ma, Khanuja, Zhang, Axelrod, Dalmia, Riesa, Rivera, Bapna, 2022), "
          "https://huggingface.co/datasets/google/fleurs, CC-BY-4.0")


def hf_url(path: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path}"


def hf_lfs_info(path: str) -> Dict[str, object]:
    d = json.loads(fetch_bytes(f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/"
                               f"{path.rsplit('/', 1)[0]}"))
    for e in d:
        if e.get("path") == path:
            lfs = e.get("lfs") or {}
            return {"sha256": lfs.get("oid"), "size": lfs.get("size", e.get("size"))}
    raise FetchError(f"{path} not found at revision {REVISION}")


def parse_tsv(text: str) -> List[Dict[str, object]]:
    rows = []
    rdr = csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)
    for i, r in enumerate(rdr, start=1):
        if len(r) < 4:
            continue
        rows.append({"row": i, "sid": r[0], "file": r[1], "raw": r[2], "text": r[3],
                     "n_samples": int(r[5]) if len(r) > 5 and r[5].isdigit() else None,
                     "gender": r[6] if len(r) > 6 else None})
    return rows


def select_rows(rows: List[Dict[str, object]], wanted: Dict[str, Sequence[int]]) -> List[Dict[str, object]]:
    by_row = {r["row"]: r for r in rows}
    out = []
    for set_name, rng in wanted.items():
        for k in rng:
            if k not in by_row:
                raise FetchError(f"test.tsv has no row {k} (only {len(rows)} rows)")
            r = dict(by_row[k])
            r["set"] = set_name
            out.append(r)
    return out


def fetch_lang(lang: str, root: Path, m: Manifest, *, get_tsv: Callable[[str], bytes],
               get_archive: Callable[[str, Path], None], wanted: Optional[Dict[str, Sequence[int]]] = None,
               split: str = "test", text_only: bool = False) -> Dict[str, int]:
    """Fetch one language. `get_tsv(code)` returns the split's TSV bytes; `get_archive(code, dest)`
    downloads and hash-checks the split's archive to `dest`. Returns {'clips': n_new, 'bytes': b}.
    With text_only, only the TSV is stored (and text.jsonl for every row); no audio is read."""
    code = LANGS[lang]
    tsv_name, _arch, prefix, _man = SPLITS[split]
    ldir = root / prefix / lang
    tsv_rel = f"{prefix}/{lang}/{tsv_name}"
    tsv = get_tsv(code)
    if not store_verified(m, root, tsv_rel, tsv, kind="tsv", lang=lang, revision=REVISION, split=split):
        raise FetchError(f"{lang}: {tsv_name} does not match the pinned hash")
    rows = parse_tsv(tsv.decode("utf-8"))
    if text_only:
        meta = [{"row": r["row"], "sid": r["sid"], "file": r["file"], "set": split, "text": r["text"]} for r in rows]
        atomic_write_text(ldir / "text.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in meta))
        return {"clips": 0, "rows": len(rows), "bytes": 0}
    wanted = wanted or ({"natural": NATURAL_ROWS, "tv": TV_ROWS} if split == "test" else {split: range(1, 11)})
    sel = select_rows(rows, wanted)
    need = {}
    for r in sel:
        rel = f"{prefix}/{lang}/{safe_basename(r['file'])}"
        r["path"] = rel
        if not m.verify_file(root, rel):
            need[r["file"]] = r
    meta = [{k: r[k] for k in ("row", "sid", "file", "path", "set", "text", "raw", "gender", "n_samples")}
            for r in sel]
    new_bytes = 0
    if need:
        tmp = root / "_tmp" / f"fleurs_{code}_{split}.tar.gz"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        get_archive(code, tmp)
        try:
            for name, data in read_tar_members(tmp, lambda n: n.rsplit("/", 1)[-1] in need):
                base = name.rsplit("/", 1)[-1]
                r = need.get(base)
                if r is None:
                    continue
                x, sr = read_wav_bytes(data)
                if sr != 16000:
                    raise FetchError(f"{base}: sample rate {sr}, expected 16000")
                if store_verified(m, root, r["path"], data, kind="clip", lang=lang, row=r["row"], sid=r["sid"],
                                  set=r["set"], seconds=round(len(x) / sr, 3)):
                    new_bytes += len(data)
                    need.pop(base)
        finally:
            tmp.unlink(missing_ok=True)
        if need:
            raise FetchError(f"{lang}: {len(need)} wanted clips missing from the archive: {sorted(need)[:3]}")
    atomic_write_text(ldir / "meta.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in meta))
    return {"clips": len(sel), "bytes": new_bytes}


def _http_archive(m: Manifest, split: str = "test"):
    def get(code: str, dest: Path) -> None:
        path = f"data/{code}/audio/{SPLITS[split][1]}"
        info = hf_lfs_info(path)
        arch = m.doc.setdefault("archives", {})
        pin = arch.get(path)
        if pin and pin["sha256"] != info["sha256"]:
            raise FetchError(f"{path}: Hub sha256 {info['sha256']} differs from manifest pin {pin['sha256']}")
        check_disk(dest.parent, int(info["size"]))
        log(f"downloading {path} ({int(info['size']) / 1e6:.0f} MB)")
        sha, size = download(hf_url(path), dest, sha256=str(info["sha256"]), size=int(info["size"]))
        arch[path] = {"sha256": sha, "bytes": size, "revision": REVISION}
    return get


def main(argv=None) -> int:
    p = base_parser(__doc__.split("\n")[0])
    p.add_argument("--langs", default=",".join(LANGS), help="comma list (default: all 15)")
    p.add_argument("--split", choices=sorted(SPLITS), default="test",
                   help="test (evaluation, default); validation or train are development data only")
    p.add_argument("--rows", help="with --split validation: 1-based row range, e.g. 1-10 (default) or 1-50")
    p.add_argument("--text-only", action="store_true", help="store the split's TSV text only, no audio")
    a = p.parse_args(argv)
    root = resolve_root(a)
    tsv_name, arch_name, _prefix, man_name = SPLITS[a.split]
    if a.split == "test" and (a.rows or a.text_only):
        p.error("--rows and --text-only are for the development splits only; the test rows are fixed")
    if a.split == "train" and not a.text_only:
        p.error("--split train is text only (pass --text-only)")
    wanted = None
    if a.rows:
        lo, _, hi = a.rows.partition("-")
        wanted = {a.split: range(int(lo), int(hi or lo) + 1)}
    sel_note = ("test.tsv rows 51-75 (natural) and 1-25 (tv voice), 1-based, file order" if a.split == "test" else
                f"{tsv_name} (development data, never scored in an evaluation)"
                + ("" if a.text_only else f", rows {a.rows or '1-10'}"))
    m = Manifest(Path(a.manifest or MANIFEST_DIR / f"{man_name}.json"), man_name, licence=LICENCE, credit=CREDIT,
                 source=f"https://huggingface.co/datasets/{REPO}", revision=REVISION, selection=sel_note)
    if a.verify_only:
        res = m.verify_all(root)
        print(json.dumps({k: len(v) for k, v in res.items()}))
        return 0 if not res["bad"] and not res["missing"] else 1
    langs = [x.strip() for x in a.langs.split(",") if x.strip()]
    if a.dry_run:
        for lang in langs:
            print(f"{lang}: {hf_url(f'data/{LANGS[lang]}/{tsv_name}')}"
                  + ("" if a.text_only else f" + {hf_url(f'data/{LANGS[lang]}/audio/{arch_name}')}"))
        return 0
    sizes = {}
    failed = []
    for lang in langs:
        try:
            r = fetch_lang(lang, root, m, get_tsv=lambda c: fetch_bytes(hf_url(f"data/{c}/{tsv_name}")),
                           get_archive=_http_archive(m, a.split), wanted=wanted, split=a.split,
                           text_only=a.text_only)
            sizes[lang] = r["bytes"]
            log(f"{lang}: {r['clips']} clips ready ({r['bytes'] / 1e6:.1f} MB new)")
        except Exception as e:  # keep going; report at the end
            failed.append(lang)
            log(f"{lang}: FAILED {type(e).__name__}: {e}")
        m.save()
    report_sizes(root, sizes)
    if failed:
        log("failed: " + ",".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
