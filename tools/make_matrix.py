#!/usr/bin/env python3
"""Build the language table from tools/languages_data.json.

Writes (all generated, do not edit by hand):
  docs/languages.json         space/static/languages.json
  docs/languages.html         space/static/languages.html
  reports/BENCHMARK.md
and copies space/static/site.css to docs/site.css so both pages look the same.

Quality tiers are worked out here from the numbers, never typed by hand.
Run: python3 tools/make_matrix.py [--check]
--check exits 1 if any generated file is out of date (for CI and tests).
"""
from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tools" / "languages_data.json"
SPACE_CONFIG = ROOT / "space" / "space-config.json"
ENGLISH_ONLY_NOTE = (
    "This demo currently runs English only. Indian languages work when you run Sunbol on your own "
    "computer (see Status in the README)."
)
REMEASURE = "to re-measure"
# The studio voice has no install command in this version: no public quality rating.
DEV_ONLY = "development only"
DEV_ONLY_TEXT = "Development only in this version"
LID_NOTE = (
    "Language detection note: Sunbol's language-detection settings (the per-language priors in "
    '`sunbol/transcriber.py`) were checked and adjusted on 72 clips from the Kathbath test set, which is '
    'also a test set in this report. Results that rely on detecting the language on Kathbath are '
    "therefore not independent, and are not used for any claim. Every number used in Sunbol's "
    'documentation either pins the language or comes from data that was not used for this tuning.'
    ' '
    'Hindi and Urdu detection was also checked, not adjusted, on 12 FLEURS test clips (rows 51-56) in '
    "this report's natural-375 set. No setting changed afterwards, and auto-mode results on those clips "
    'back no claim.'
)
RULE_MARGIN_NOTE = (
    'RULE_MARGIN = 1.2 was set by hand; no record exists of the data it was chosen on. MUCS Roman-script '
    'results are report only and back no claim.'
)
NUMBERS_TEXT = {"words": "Numbers read as words", "digits": "Numbers kept as digits"}

TIER_ORDER = ["Good", "Fair", "Experimental", "Not measured"]


def stt_tier(stt: dict) -> str:
    wer, cer = stt.get("wer"), stt.get("cer")
    if wer is None and cer is None:
        return "Not measured"
    if (wer is not None and wer <= 25) or (cer is not None and cer <= 8):
        return "Good"
    if wer is not None and wer <= 40:
        return "Fair"
    return "Experimental"


def load() -> dict:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    seen = set()
    for lang in data["languages"]:
        code = lang["code"]
        if code in seen:
            raise SystemExit(f"make_matrix: language {code} listed twice")
        seen.add(code)
        for key in ("name", "native", "dir", "stt", "tts"):
            if key not in lang:
                raise SystemExit(f"make_matrix: {code} has no {key}")
        if lang["dir"] not in ("ltr", "rtl"):
            raise SystemExit(f"make_matrix: {code} dir must be ltr or rtl")
        if lang.get("numbers") not in NUMBERS_TEXT:
            raise SystemExit(f"make_matrix: {code} numbers must be words or digits")
        studio = lang["tts"].get("studio")
        if studio and studio.get("status") == DEV_ONLY and studio.get("quality"):
            raise SystemExit(f"make_matrix: {code} studio voice is development only, so it has no quality")
    return data


def needs_remeasure(lang: dict) -> bool:
    parts = [lang["stt"], *lang["tts"].values()]
    return any(p.get("status") == REMEASURE for p in parts)


def summary(data: dict) -> dict:
    langs = data["languages"]
    indian = [l for l in langs if l.get("scheduled")]
    tiers = {l["code"]: stt_tier(l["stt"]) for l in langs}
    measured = [l for l in indian if tiers[l["code"]] in ("Good", "Fair")]
    return {
        "scheduled": len(indian),
        "measured": len(measured),
        "good": sum(1 for l in measured if tiers[l["code"]] == "Good"),
        "fair": sum(1 for l in measured if tiers[l["code"]] == "Fair"),
        "experimental": sorted(l["code"] for l in indian if tiers[l["code"]] == "Experimental"),
        "not_measured": sorted(l["code"] for l in indian if tiers[l["code"]] == "Not measured"),
        "studio_good": sum(1 for l in indian if l["tts"].get("studio", {}).get("quality") == "Good"),
    }


def public_json(data: dict) -> dict:
    out = []
    for l in data["languages"]:
        stt = l["stt"]
        tts = l["tts"]
        out.append(
            {
                "code": l["code"],
                "name": l["name"],
                "native": l["native"],
                "script": l.get("script"),
                "dir": l["dir"],
                "scheduled": bool(l.get("scheduled")),
                "stt": {
                    "tier": stt_tier(stt),
                    "wer": stt.get("wer"),
                    "cer": stt.get("cer"),
                    "test_set": stt.get("test_set"),
                    "engine": stt.get("engine"),
                    "note": stt.get("note"),
                },
                "tts": {
                    k: {
                        "voice": v.get("voice"),
                        "quality": DEV_ONLY_TEXT if v.get("status") == DEV_ONLY else (v.get("quality") or "Not measured"),
                        "note": v.get("note"),
                    }
                    for k, v in tts.items()
                },
                "numbers": NUMBERS_TEXT[l["numbers"]],
                "remeasure": needs_remeasure(l),
            }
        )
    return {
        "generated_by": "tools/make_matrix.py from tools/languages_data.json; do not edit",
        "summary": summary(data),
        "tier_rules": data["tier_rules"],
        "languages": out,
    }


def fmt(x) -> str:
    if x is None:
        return ""
    return f"{x:g}" if isinstance(x, float) else str(x)


def pct(x) -> str:
    """WER/CER with two decimals, so columns line up (16.90, not 16.9)."""
    return "" if x is None else f"{x:.2f}"


def tier_cell(tier: str) -> str:
    slug = tier.lower().replace(" ", "-")
    return f'<span class="tier tier-{slug}">{html.escape(tier)}</span>'


def render_html(data: dict, *, where: str) -> str:
    e = html.escape
    s = summary(data)
    any_old = any(needs_remeasure(l) for l in data["languages"])
    rows = []
    for l in data["languages"]:
        stt = l["stt"]
        t = stt_tier(stt)
        nums = ""
        if stt.get("wer") is not None:
            nums = (
                f'<span class="nums"><span>WER {pct(stt["wer"])}</span> '
                f'<span>CER {pct(stt["cer"])}</span></span>'
            )
        note = f'<span class="cell-note">{e(stt["note"])}</span>' if stt.get("note") else ""
        studio = l["tts"].get("studio")
        light = l["tts"].get("light")

        def voice(v, show_name):
            if not v:
                return '<span class="none">Not available</span>'
            if v.get("status") == DEV_ONLY:
                extra = f'<span class="cell-note">{e(v["note"])}</span>' if v.get("note") else ""
                return f'<span class="none">{e(DEV_ONLY_TEXT)}</span>{extra}'
            q = v.get("quality") or "Not measured"
            name = f'<span class="cell-note">{e(v["voice"])}</span>' if show_name else ""
            extra = f'<span class="cell-note">{e(v["note"])}</span>' if v.get("note") else ""
            return f"{tier_cell(q)}{name}{extra}"

        mark = ' <span class="old" title="first-build figure">*</span>' if needs_remeasure(l) else ""
        rows.append(
            "<tr>"
            f'<th scope="row"><span class="lname">{e(l["name"])}{mark}</span>'
            f'<span class="native" lang="{e(l["code"])}" dir="{e(l["dir"])}">{e(l["native"])}</span></th>'
            f'<td data-label="Speech to text">{tier_cell(t)}{nums}{note}</td>'
            f'<td data-label="Test set">{e(stt.get("test_set") or "None yet")}</td>'
            f'<td data-label="Studio voice">{voice(studio, False)}</td>'
            f'<td data-label="Light voice">{voice(light, True)}</td>'
            f'<td data-label="Numbers">{e(NUMBERS_TEXT[l["numbers"]])}</td>'
            "</tr>"
        )
    old_note = (
        '<p class="callout">* These figures come from the first build and are being measured again on '
        f"the current code ({e(REMEASURE)}). They may change.</p>"
        if any_old
        else ""
    )
    back = '<a href="./">Back to the demo</a>' if where == "space" else ""
    scope = ""
    if where == "space" and SPACE_CONFIG.exists():
        langs = json.loads(SPACE_CONFIG.read_text(encoding="utf-8")).get("languages", [])
        if langs == ["en"]:
            scope = f'<p class="callout scope-note">{e(ENGLISH_ONLY_NOTE)}</p>\n'
    repo = data.get("repo_url") or ""
    rules = "".join(
        f"<li>{tier_cell(k)} {e(v)}</li>" for k, v in data["tier_rules"].items()
    )
    nav = " ".join(x for x in (back, f'<a href="{e(repo)}">Source code</a>') if x)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sunbol languages</title>
<meta name="description" content="Which Indian languages Sunbol handles, and how well: {s['scheduled']} Indian languages supported, {s['measured']} measured so far.">
<link rel="stylesheet" href="site.css">
</head>
<body class="page-languages">
<main class="wrap">
<nav class="topnav">{nav}</nav>
{scope}<h1>Languages</h1>
<p class="lede">Speech to text covers {s['scheduled']} Indian languages and English ({s['measured']} measured so far). Each row says how well it does on a public test, so you can decide before you build on it.</p>
{old_note}
<div class="table-wrap">
<table class="matrix">
<thead><tr><th scope="col">Language</th><th scope="col">Speech to text</th><th scope="col">Test set</th><th scope="col">Studio voice</th><th scope="col">Light voice</th><th scope="col">Numbers</th></tr></thead>
<tbody>
{chr(10).join(rows)}
</tbody>
</table>
</div>
<h2>How to read this</h2>
<p>WER is the share of words that came out wrong; CER is the same for letters. Lower is better. Indian scripts join letters into words differently from English, so CER is often the fairer number.</p>
<ul class="rules">{rules}</ul>
<p>Numbers: in the languages marked "Numbers read as words", numbers (including rupee amounts in lakh and crore) and dates are read aloud as words. The other languages keep the digits, with the warning <code>number_words_unavailable</code>. Number reading has not been checked by native speakers yet.</p>
<p>The studio voice is AI4Bharat's Indic Parler-TTS; it sounds best and is slow on a CPU, and in this version it is for development only, so it has no rating here. Light voices are smaller and faster. Voices are rated by a round trip: Sunbol speaks a sentence, its speech-to-text engine reads it back, and the two are compared. That catches wrong or missing words, not how natural the voice sounds.</p>
</main>
</body>
</html>
"""


def fmt_status(x: dict) -> str:
    st = x.get("status")
    return f" ({st})" if st else ""


def render_benchmark(data: dict) -> str:
    s = summary(data)
    b = data["benchmarks"]
    lines = [
        "# Benchmark",
        "",
        "Generated by `tools/make_matrix.py` from `tools/languages_data.json`. Do not edit by hand.",
        "",
        LID_NOTE,
        "",
        RULE_MARGIN_NOTE,
        "",
    ]
    dev = data.get("development_only", {})
    if any(needs_remeasure(l) for l in data["languages"]) or any(
        v.get("status") == REMEASURE for v in [*b.values(), *dev.values()]
    ):
        lines += [
            f"> Figures marked ({REMEASURE}) come from the first build and are being measured again on the",
            "> current code. They may change.",
            "",
        ]
    lines += [
        "## Speech to text, natural speech",
        "",
        f"{s['scheduled']} Indian languages supported, {s['measured']} measured so far "
        f"({s['good']} Good, {s['fair']} Fair). Not measured yet: {', '.join(s['not_measured']) or 'none'}. "
        f"Experimental: {', '.join(s['experimental']) or 'none'}.",
        "",
        "| Language | Code | Tier | WER | CER | Test set | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for l in data["languages"]:
        st = l["stt"]
        lines.append(
            f"| {l['name']} | {l['code']} | {stt_tier(st)} | {pct(st.get('wer'))} | {pct(st.get('cer'))} | "
            f"{st.get('test_set') or ''} | {st.get('status') or ''} |"
        )
    lines += ["", "Tier rules: " + "; ".join(f"{k}: {v}" for k, v in data["tier_rules"].items()) + ".", ""]
    lines += ["## Speed and other tests", "", "| What | Result | Status |", "|---|---|---|"]
    for key, v in b.items():
        what = v.get("what", key)
        if "value" in v:
            res = fmt(v["value"])
        elif "wer" in v:
            res = f"WER {fmt(v['wer'])}, CER {fmt(v['cer'])}"
        elif key == "given_speed_wer":
            res = "atempo " + ", ".join(f"{k}x {fmt(x)}" for k, x in v["atempo"].items())
            res += "; resampled " + ", ".join(f"{k}x {fmt(x)}" for k, x in v["resampled"].items())
        elif key == "noise_20db_wer_increase":
            res = (
                f"TV/music +{fmt(v['tv_music'])}, nearby talker +{fmt(v['neighbour_talker'])}, "
                f"cafe/street/station/fan {v['cafe_street_station_fan']} (goal {fmt(v['goal'])})"
            )
        else:
            res = ""
        lines.append(f"| {what} | {res} | {v.get('status') or ''} |")
    lines += [
        "",
        "## Voices (round trip)",
        "",
        "| Language | Studio voice | Light voice |",
        "|---|---|---|",
    ]
    for l in data["languages"]:
        st = l["tts"].get("studio")
        li = l["tts"].get("light")
        cell = lambda v: (
            "not available" if not v
            else DEV_ONLY_TEXT.lower() if v.get("status") == DEV_ONLY
            else f"{v.get('quality') or 'Not measured'}{fmt_status(v)}"
        )
        lines.append(f"| {l['name']} | {cell(st)} | {cell(li)} |")
    if dev:
        lines += [
            "",
            "## Development only",
            "",
            "Not part of a plain install in this version.",
            "",
            "| What | Result | Status |",
            "|---|---|---|",
        ]
        for key, v in dev.items():
            lines.append(f"| {v.get('what', key)} | {fmt(v.get('value'))} | {DEV_ONLY}; {v.get('status') or ''} |")
    lines.append("")
    return "\n".join(lines)


def outputs(data: dict) -> dict[Path, str]:
    pj = json.dumps(public_json(data), ensure_ascii=False, indent=1) + "\n"
    return {
        ROOT / "docs" / "languages.json": pj,
        ROOT / "space" / "static" / "languages.json": pj,
        ROOT / "docs" / "languages.html": render_html(data, where="docs"),
        ROOT / "space" / "static" / "languages.html": render_html(data, where="space"),
        ROOT / "reports" / "BENCHMARK.md": render_benchmark(data),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if generated files are out of date")
    args = ap.parse_args(argv)
    data = load()
    outs = outputs(data)
    css_src = ROOT / "space" / "static" / "site.css"
    css_dst = ROOT / "docs" / "site.css"
    stale = []
    for path, text in outs.items():
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    if css_src.exists():
        if args.check:
            if not css_dst.exists() or css_dst.read_bytes() != css_src.read_bytes():
                stale.append(css_dst)
        else:
            shutil.copyfile(css_src, css_dst)
    if stale:
        for p in stale:
            print(f"make_matrix: out of date: {p.relative_to(ROOT)}", file=sys.stderr)
        print("make_matrix: run python3 tools/make_matrix.py", file=sys.stderr)
        return 1
    s = summary(data)
    print(
        f"make_matrix: {s['scheduled']} Indian languages, {s['measured']} measured "
        f"({s['good']} Good, {s['fair']} Fair); wrote {len(outs)} files"
        + ("" if args.check else " and docs/site.css")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
