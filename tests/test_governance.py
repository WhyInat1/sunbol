"""Guards on what Sunbol's public files say and contain.

- No private or internal names anywhere in the repository.
- No sign of speed "auto" (withdrawn in v0.1) in public files.
- Public wording that was agreed for v0.1 stays exactly as agreed.
- No claims Sunbol can't back up (README, CHANGES and the other public pages).
- Release check: with SUNBOL_RELEASE=1, no placeholder or "to re-measure" figure is left.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RELEASE = os.environ.get("SUNBOL_RELEASE") == "1"
SELF = Path(__file__).resolve()

TEXT_SUFFIXES = {
    ".md", ".txt", ".py", ".toml", ".json", ".html", ".css", ".js", ".mjs", ".ts", ".sh",
    ".yml", ".yaml", ".cfg", ".ini", "",
}


def tracked_files() -> list[Path]:
    """Files git tracks (or would track), so the scan sees what ships."""
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            check=True, capture_output=True,
        ).stdout.decode()
        paths = [ROOT / p for p in out.split("\0") if p]
    except (OSError, subprocess.CalledProcessError):
        paths = [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts and "node_modules" not in p.parts]
    return sorted(p for p in paths if p.is_file() and p.suffix in TEXT_SUFFIXES and p.name != "package-lock.json")


def read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return ""


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def public_files() -> list[Path]:
    """What users read: docs, the demo, the JS client and its README, top-level docs."""
    out = []
    for p in tracked_files():
        r = rel(p)
        if "/" not in r and p.suffix in (".md", ".json", ""):
            out.append(p)
        elif r.startswith(("docs/", "space/", "docker/", "examples/")) or r == "js/README.md" or r.startswith("js/src/"):
            out.append(p)
    return out


# ---------------------------------------------------------------- private names

BANNED = [
    (re.compile(r"scratchpad|/tmp/cl[a]ude|/home/cl[a]ude|/mnt/user-data", re.I), "local machine path"),
    (re.compile(r"\bCTO\b|\bCSO\b"), "internal role"),
    (re.compile(r"five[- ]agent|testing[- ]lead|audit[- ]lead|creative[- ]director|dev(elopment)?[- ]lead|code[- ]dev", re.I), "internal role or process"),
    (re.compile(r"\bhallmark\b", re.I), "internal review process"),
    (re.compile(r"Cl[a]ude-Session|cl[a]ude\.ai/code", re.I), "internal session link"),
    (re.compile(r"REBUILD-SPEC|PLAN\.md|DECISIONS\.md", re.I), "internal planning file"),
]


def test_no_private_or_internal_names_anywhere():
    hits = []
    for p in tracked_files():
        if p == SELF:
            continue
        text = read(p)
        for rx, why in BANNED:
            for m in rx.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                hits.append(f"{rel(p)}:{line}: {why}: {m.group(0)!r}")
    assert not hits, "\n".join(hits)


PRIVATE_WORDS_ENV = "SUNBOL_PRIVATE_WORDS_FILE"   # a file OUTSIDE the repo: one private word or address per line


def private_words() -> list[str]:
    f = os.environ.get(PRIVATE_WORDS_ENV)
    if not f:
        return []
    p = Path(f).resolve()
    assert ROOT not in p.parents, f"{PRIVATE_WORDS_ENV} must point outside the repository"
    return [w.strip() for w in p.read_text("utf-8").splitlines() if w.strip() and not w.lstrip().startswith("#")]


def every_tracked_file() -> list[Path]:
    """Every file git tracks (or would track), whatever its type: lock files, fixtures and binaries included."""
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        check=True, capture_output=True,
    ).stdout.decode()
    return sorted(p for p in (ROOT / r for r in out.split("\0") if r) if p.is_file())


def test_no_private_words_in_any_tracked_file_or_path():
    words = private_words()
    if not words:
        if RELEASE:
            pytest.fail(f"release check: set {PRIVATE_WORDS_ENV} (a file outside the repo)")
        pytest.skip(f"set {PRIVATE_WORDS_ENV} to scan for private words")
    rx = re.compile("|".join(re.escape(w) for w in words), re.I)
    hits = []
    for p in every_tracked_file():                 # no SELF exemption: this file holds no private word
        shown = rx.sub("<private word>", rel(p))   # the place is reported, never the word, even in a path
        if rx.search(rel(p)):
            hits.append(f"{shown}: path")
        text = p.read_bytes().decode("utf-8", "replace")
        for m in rx.finditer(text):
            hits.append(f"{shown}:{text.count(chr(10), 0, m.start()) + 1}: private word")
    assert not hits, "\n".join(hits)               # never prints the word itself


def test_private_word_hits_never_print_the_word(tmp_path, monkeypatch):
    word = "zqvprobeword"
    (tmp_path / "list").mkdir()
    (tmp_path / "list" / "words.txt").write_text(word + "\n", "utf-8")
    repo = tmp_path / "repo"
    f = repo / f"x{word}x" / "a.txt"
    f.parent.mkdir(parents=True)
    f.write_text(f"line one\nsays {word.upper()} here\n", "utf-8")
    mod = sys.modules[__name__]
    monkeypatch.setenv(PRIVATE_WORDS_ENV, str(tmp_path / "list" / "words.txt"))
    monkeypatch.setattr(mod, "ROOT", repo)
    monkeypatch.setattr(mod, "every_tracked_file", lambda: [f])
    with pytest.raises(AssertionError) as exc:
        test_no_private_words_in_any_tracked_file_or_path()
    msg = str(exc.value)
    assert ": path" in msg and ":2: private word" in msg and "<private word>" in msg
    assert word not in msg.lower(), "a hit printed the private word"


# ---------------------------------------------------------------- speed "auto"

SPEED_AUTO = re.compile(r"""speed["']?\s*[=:]\s*\\?["']?auto\b|--speed[= ]auto""", re.I)


def test_speed_auto_regex_catches_the_forms_it_should():
    for bad in ['speed="auto"', "speed='auto'", "speed: auto", '"speed": "auto"', "--speed auto", "--speed=auto", 'speed=\\"auto\\"', "SPEED = AUTO"]:
        assert SPEED_AUTO.search(bad), bad
    for ok in ['speed="off"', "speed=2", 'speed_kind="auto"', 'speed "auto" (Sunbol finding', "--speed 2", "--speed-kind auto"]:
        assert not SPEED_AUTO.search(ok), ok


def test_no_speed_auto_in_public_files():
    hits = []
    for p in public_files():
        for m in SPEED_AUTO.finditer(read(p)):
            hits.append(f"{rel(p)}: {m.group(0)!r}")
    assert not hits, "\n".join(hits)


SPEED_AUTO_ALLOWED = ("python/sunbol/transcriber.py",
                      '        # evaluation only: allows speed="auto"; never set by the CLI or server')


def test_no_speed_auto_in_library_source():
    """CLI help and server messages live in python/: only the one required comment line may match."""
    hits = []
    for p in tracked_files():
        r = rel(p)
        if not (r.startswith("python/sunbol/") and r.endswith(".py")):
            continue
        for i, line in enumerate(read(p).splitlines(), 1):
            if SPEED_AUTO.search(line):
                hits.append((r, line, i))
    allowed = [h for h in hits if (h[0], h[1]) == SPEED_AUTO_ALLOWED]
    others = [f"{r}:{i}: {line.strip()!r}" for r, line, i in hits if (r, line) != SPEED_AUTO_ALLOWED]
    assert len(allowed) == 1, f"the required comment must appear exactly once in {SPEED_AUTO_ALLOWED[0]}: {allowed}"
    assert not others, "\n".join(others)


def test_demo_has_no_speed_control():
    html = read(ROOT / "space/static/index.html").lower()
    js = read(ROOT / "space/static/app.js").lower()
    assert "speed" not in html
    assert "speed" not in js


# ---------------------------------------------------------------- agreed wording

TAGLINE = "**Listen. Speak. 22 Indian languages and English, on your own computer, with no account. Open source (MIT).**"
INTRO = (
    "Sunbol is a free, open-source speech engine for Indian languages that you run yourself, as a Python library or a "
    "small server. It turns speech into text in 22 Indian languages and English (13 Indian languages measured so far: "
    "see the table), reads text aloud in English, with an experimental Hindi voice, writes Hinglish the way people type "
    "it in chat (experimental), "
    "and reads rupee amounts in lakh and crore. It runs on an ordinary CPU with no account and no cloud API key, and it "
    "speaks the same API as OpenAI's speech endpoints, so existing OpenAI code works by changing `base_url`. It is built "
    "on AI4Bharat's IndicConformer and Indic Parler-TTS models. MIT licensed: anyone can use it, build on it, ship it. "
    "This is an alpha: read the Status note below before you install."
)
# The Hindi line keeps its approved form; N and X come from the release-candidate measurement.
HINDI_LINE = re.compile(
    r"^\*\*One hour of Hindi audio becomes text in about (N|[1-9][0-9]*) minutes on a 2-core CPU, with no per-minute "
    r"fee\*\* \(measured: RTF (X|[0-9]\.[0-9]{1,3}), \[reports/BENCHMARK\.md\]\(https://github\.com/WhyInat1/sunbol/blob/main/reports/BENCHMARK\.md\); this needs "
    r"the Indian-language models, see Status\)\.$",
    re.M,
)
SPACE_H1 = "Listen. Speak. Indian languages and English."
SPACE_LEDE = (
    "Free and open source (MIT). Speak or upload audio to get text, or type something to hear it. "
    "This demo runs on a small free computer, so give it a few seconds."
)
GOVERNANCE = "Sunbol's code is MIT-licensed, so every released version stays free to use, change and share."
FAQ_CPU = ("Speech-to-text for Indian languages runs well on a CPU (English, which uses Whisper, is about 8 times slower "
           "than Hindi on 2 cores; see Known limits).")
KNOWN_LIMITS = [
    "Background speech is written down too",
    "+6.4 and +4.0 WER points at 20 dB, against a goal of 3",
    "Cafe, street, station and fan noise cost less than 1 point at 20 dB",
    'Use `speed_kind="resampled"`',
    "10 of 11 tries on 7 recordings at 2.5x to 4x, in earlier testing",
    "English (Whisper) is about 8 times slower than Hindi on 2 cores: 0.808 seconds of work per second of audio in our speed test",
    "Kanglish and Tanglish",
    "8 of the 22 Indian languages are not measured yet",
    "Sindhi comes out in a different script",
    "The studio voice is for development only in this version, and it is slow on a CPU.",
]
# Exact Known-limits lines shared by README and CHANGES.
LIMIT_URDU = (
    "- Urdu: spoken Urdu and Hindi sound almost the same, so when Sunbol detects the language by itself it usually "
    "answers Hindi and writes in Devanagari. For Urdu script, pass `language=\"ur\"`."
)
LIMIT_NUMBERS = (
    "- Numbers (including rupee amounts in lakh and crore) and dates are read as words in English, Hindi, Marathi, "
    "Kannada, Tamil, Telugu and Malayalam. Other languages keep the digits, with the warning `number_words_unavailable`. "
    "Number reading has not been checked by native speakers yet, and Telugu had mistakes in earlier testing."
)
LIMIT_STUDIO = "- The studio voice is for development only in this version, and it is slow on a CPU."
LIMIT_CARTOON = (
    '- When you pass a speed with `speed_kind="auto"`, a high-pitched (cartoon-like) voice can be mistaken for sped-up '
    'audio (10 of 11 tries on 7 recordings at 2.5x to 4x, in earlier testing). Use `speed_kind="resampled"` for such audio.'
)
LIMIT_DOCKER = (
    "- The Docker recipe (`docker/Dockerfile`) and the demo Space image were not built with Docker for this alpha. Their "
    "install steps, image guard and licence check were run in a Python 3.13 virtual environment instead (the images use "
    "Python 3.12). If a build fails, please open an issue."
)
STATUS_TTS = (
    "- **Text to speech in a plain install: English and Hindi.** These are the light voices (Kokoro); the Hindi one is "
    "experimental. The studio voice for the other Indian languages (AI4Bharat's Indic Parler-TTS) is in the code but has no "
    "install command in this version: its model is gated by AI4Bharat (it needs a Hugging Face login and accepting their "
    "terms), and the extra software it needs is not packaged yet. It is for development only."
)
FAQ_HINGLISH = (
    "This is experimental: in earlier testing it caught about a quarter to a half of mixed sentences, and in a text-only "
    "check on 2,359 formal, news-style Hindi sentences, about 5 in 100 would have been written in Roman letters by "
    "mistake."
)


def _summary() -> dict:
    return json.loads(read(ROOT / "docs/languages.json"))["summary"]


def test_readme_wording():
    readme = read(ROOT / "README.md")
    lines = readme.splitlines()
    assert lines[2] == TAGLINE, "README line 3 must be the agreed tagline"
    assert INTRO in readme
    m = HINDI_LINE.search(readme)
    assert m, "the Hindi line must keep its approved form and cite reports/BENCHMARK.md"
    assert "0.033" not in readme and "about 2 minutes" not in readme, "the int8 number does not describe the fp32 build"
    data = json.loads(read(ROOT / "tools/languages_data.json"))
    bench = data["benchmarks"]["hindi_stt_rtf"]
    if m.group(1) == "N" or m.group(2) == "X":
        assert m.group(1) == "N" and m.group(2) == "X", "fill N and X together"
        assert "to re-measure" in readme[m.end():m.end() + 200], "an unfilled Hindi line must be marked to re-measure"
        assert bench["status"] == "to re-measure"
    else:
        assert float(m.group(2)) == bench["value"], "README RTF must match the data file"
    assert FAQ_CPU in readme
    assert "| Account / cloud API key | None (`sunbol serve` makes a local key) |" in readme
    assert 'pip install "sunbol[whisper]"' in readme and "sunbol transcribe call.mp3" in readme
    assert 'language="kn"' in readme and "r.text" in readme and 'r["language_confidence"]' in readme and "r.warnings" in readme
    assert re.search(r"sunbol speak .* -l hi -o paid\.wav", readme)
    assert "base_url=" in readme
    known = readme.split("## Known limits", 1)[1].split("\n## ", 1)[0]
    for phrase in KNOWN_LIMITS:
        assert phrase in known, phrase
    for line in (LIMIT_URDU, LIMIT_NUMBERS, LIMIT_STUDIO, LIMIT_CARTOON):
        assert line in known.splitlines(), line[:60]
    assert known.index("- Sindhi") < known.index(LIMIT_URDU), "the Urdu line comes after the Sindhi line"
    assert STATUS_TTS in readme.split("## Status", 1)[1].split("\n## ", 1)[0].splitlines()
    assert FAQ_HINGLISH in readme
    assert "| GPU | Not needed. |" in readme
    assert "**Do I need a GPU?** No." in readme and "The studio voice (development only in this version) is slow on a CPU." in readme
    assert ("For this alpha the recipe was checked without Docker (the same install steps in a Python virtual environment), "
            "so please tell us if the build fails.") in readme


@pytest.mark.skipif(not RELEASE, reason="release check: set SUNBOL_RELEASE=1")
def test_release_readme_hindi_line_is_the_rc_measurement():
    """X is the release-candidate RTF (rounded up to 3 decimals) and N = X x 60 rounded half up (minimum 1)."""
    from decimal import ROUND_HALF_UP, Decimal

    m = HINDI_LINE.search(read(ROOT / "README.md"))
    assert m and m.group(1) != "N" and m.group(2) != "X", "fill the Hindi line from the RC measurement"
    bench = json.loads(read(ROOT / "tools/languages_data.json"))["benchmarks"]["hindi_stt_rtf"]
    assert re.fullmatch(r"measured \d{4}-\d{2}-\d{2}", bench["status"]), bench["status"]
    x = Decimal(m.group(2))
    assert x == Decimal(str(bench["value"])), "README X must equal languages_data.json hindi_stt_rtf"
    n = max(1, int((x * 60).quantize(Decimal(1), rounding=ROUND_HALF_UP)))
    assert int(m.group(1)) == n, f"N must be round(X x 60) = {n}"


def test_changes_wording():
    changes = read(ROOT / "CHANGES.md")
    known = changes.split("### Known limits", 1)[1]
    for line in (LIMIT_URDU, LIMIT_NUMBERS, LIMIT_STUDIO, LIMIT_CARTOON, LIMIT_DOCKER):
        assert line in known.splitlines(), line[:60]
    assert "Manipuri number words" not in changes and "open bugs" not in changes
    assert ("- **Text to speech.** Light voices that run on any CPU: Kokoro for English and an experimental Hindi voice. "
            "The studio "
            "voice (AI4Bharat's Indic Parler-TTS, for Indian languages and English) is in the code for development and "
            "testing only; it has no install command in this version.") in changes
    assert ("Hindi mixed with English is detected and written the way people type it in chat: Sunbol's spelling rules, "
            "checked word by word by AI4Bharat's IndicXlit.") in changes
    assert ("- **Images add no GPL component** (apart from GCC runtime libraries under the GCC Runtime Library Exception, "
            "which numpy and ctranslate2 bundle). The demo Space and the Docker image leave out PyAV and ffmpeg,") in changes
    assert "the licence texts of the LGPL and GCC runtime libraries they include" in changes


def test_how_it_works_and_model_licences_wording():
    hiw = read(ROOT / "docs/how-it-works.md")
    assert ("2. **Speak it.** Kokoro gives an English voice and an experimental Hindi voice that run on an ordinary "
            "CPU. The studio voice (AI4Bharat's "
            "Indic Parler-TTS) sounds the most natural and covers most Indian languages, but it is slow on a CPU, and in "
            "this version it is for development only.") in hiw
    assert ("5. **Tidy the text.** Hindi mixed with English (Hinglish) is written in Roman letters, the way people type it "
            "in chat. Sunbol's own spelling rules give the chat-style spelling, and AI4Bharat's IndicXlit model checks each "
            "word and replaces the spelling when it finds it clearly wrong. Pass `script=\"native\"` to keep Devanagari.") in hiw
    ml = read(ROOT / "MODEL_LICENSES.md")
    assert "Sunbol runs it as ONNX on CPU." in ml
    assert "| IndicXlit (AI4Bharat) | Checking the Roman spelling of Hinglish words |" in ml
    assert ("Gated by AI4Bharat, so it loads only from a development mirror with `SUNBOL_ALLOW_DEV_MIRRORS=1`. "
            "Development only in this version: no install command. See \"Provenance notes\"") in ml
    assert ("| PyTorch, transformers, parler-tts | BSD-style / Apache-2.0 / Apache-2.0 | Only for the studio voice, which is "
            "development only in this version; no Sunbol extra installs them |") in ml
    assert ("We have not yet confirmed with AI4Bharat how this applies to the released model; until we do, treat it as an "
            "open question.") in ml
    assert ("pip installs it from PyPI, and Sunbol's demo Space and Docker image leave it out. numpy and ctranslate2 wheels "
            "also bundle GCC runtime libraries (libgfortran, libgomp) under the GCC Runtime Library Exception.") in ml


def test_no_int8_or_studio_extra_in_public_files():
    hits = []
    for p in public_files():
        for m in re.finditer(r"\bint8\b|tts-studio|rated Good", read(p)):
            hits.append(f"{rel(p)}: {m.group(0)!r}")
    assert not hits, "\n".join(hits)


def test_language_table_numbers_follow_the_code():
    sys.path.insert(0, str(ROOT / "python"))
    from sunbol.text import numwords

    data = json.loads(read(ROOT / "tools/languages_data.json"))
    for l in data["languages"]:
        assert l["numbers"] == ("words" if numwords.supported(l["code"]) else "digits"), l["code"]
        studio = l["tts"].get("studio")
        if studio:
            assert studio["status"] == "development only" and "quality" not in studio, l["code"]
    ur = [l for l in data["languages"] if l["code"] == "ur"][0]
    assert ur["stt"]["note"] == 'Pin language="ur" for Urdu script; auto-detect usually answers Hindi.'
    html = read(ROOT / "docs/languages.html")
    assert html.count("Numbers read as words") >= 7 and "Numbers kept as digits" in html
    assert "Development only in this version" in html
    assert "studio_voice_slowdown" not in data["benchmarks"], "the studio voice is not in the public speed table"
    for key, v in data.get("development_only", {}).items():
        assert v.get("value") is not None and re.fullmatch(r"measured \d{4}-\d{2}-\d{2}", v["status"]), (
            f"{key}: a development-only figure is measured on the current code or dropped, never 'to re-measure'")


def test_counts_in_copy_match_the_language_table():
    s = _summary()
    readme = read(ROOT / "README.md")
    assert f"in {s['scheduled']} Indian languages and English ({s['measured']} Indian languages measured so far" in readme
    assert f"{len(s['not_measured'])} of the {s['scheduled']} Indian languages are not measured yet" in readme
    assert f"({s['scheduled']} Indian languages supported, {s['measured']} measured so far)" in read(ROOT / "space/README.md")
    assert f"({s['scheduled']} Indian languages supported, {s['measured']} measured so far)" in read(ROOT / "space/static/index.html")


def test_space_wording():
    html = read(ROOT / "space/static/index.html")
    h1 = re.search(r"<h1>(.*?)</h1>", html, re.S).group(1)
    assert re.sub(r"<[^>]+>", "", h1) == SPACE_H1
    assert SPACE_LEDE in html
    readme = read(ROOT / "space/README.md")
    assert readme.startswith("---\n") and "\nsdk: docker\n" in readme and "\napp_port: 7860\n" in readme
    assert "\nlicense: mit\n" in readme
    assert SPACE_LEDE in readme


def test_governance_line():
    assert GOVERNANCE in read(ROOT / "GOVERNANCE.md")


def test_space_never_turns_on_dev_mirrors():
    for name in ("space/start.sh", "space/Dockerfile", "space/requirements.txt", "space/proxy.py", "docker/Dockerfile"):
        text = read(ROOT / name)
        assert not re.search(r"SUNBOL_ALLOW_DEV_MIRRORS\s*=\s*['\"]?1", text), name
    assert "unset SUNBOL_ALLOW_DEV_MIRRORS" in read(ROOT / "space/start.sh")


# ---------------------------------------------------------------- claims

CLAIM_FILES = ["README.md", "CHANGES.md", "space/README.md", "space/static/index.html", "docs/how-it-works.md", "docs/languages.html", "js/README.md"]


@pytest.mark.parametrize("name", CLAIM_FILES)
def test_no_claims_we_cannot_back_up(name):
    text = read(ROOT / name)
    flat = re.sub(r"\s+", " ", text)
    assert not re.search(r"\bforever\b", flat, re.I), "never 'forever'"
    assert not re.search(r"\bevery Indian language\b", flat, re.I), "not 'every Indian language' in v0.1"
    assert not re.search(r"\bvoice[- ]agents?\b", flat, re.I), "no voice agent in v0.1"
    assert not re.search(r"\blaptop\b", flat, re.I), "no laptop speed claims"
    assert not re.search(r"\b(better|more accurate|faster) than (OpenAI|Google|Sarvam|Deepgram|Whisper|Azure|AWS)\b", flat, re.I)
    # The pinned README tagline (test_readme_wording) is qualified by the intro directly under it.
    scan = flat.replace(TAGLINE, "", 1) if name == "README.md" else flat
    for m in re.finditer(r"22 Indian languages", scan):
        before = scan[max(0, m.start() - 8) : m.start()]
        after = scan[m.end() : m.end() + 80]
        assert "measured so far" in after or before.endswith("of the ") or "13 measured" in after, (
            f"unqualified '22 Indian languages' near: ...{scan[max(0, m.start() - 40) : m.end() + 60]}..."
        )


def test_generated_files_are_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "tools/make_matrix.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert read(ROOT / "docs/site.css") == read(ROOT / "space/static/site.css")
    assert read(ROOT / "docs/languages.json") == read(ROOT / "space/static/languages.json")


# ---------------------------------------------------------------- release placeholders

PLACEHOLDER = re.compile(r"TODO\(maintainer|TODO-maintainer-org|\{\{CONTACT\}\}")
REMEASURE = "to re-measure"
# Files that talk about the placeholders on purpose.
PLACEHOLDER_DOCS = {"docs/RELEASING.md", "js/scripts/check-pack.mjs", "tools/make_matrix.py", "tools/fill_notice.py"}
FSD_BEGIN = "=== BEGIN FSD50K CC BY CLIPS (generated) ==="
FSD_CLIPS_EXPECTED = 61


def release_problems() -> dict[str, list[str]]:
    problems: dict[str, list[str]] = {}
    for p in tracked_files():
        r = rel(p)
        if p == SELF or r in PLACEHOLDER_DOCS or r.startswith(("tests/", "eval/")):
            continue
        text = read(p)
        found = sorted(set(PLACEHOLDER.findall(text)))
        if REMEASURE in text:
            found.append(REMEASURE)
        if found:
            problems[r] = found
    notice = read(ROOT / "NOTICE")
    assert FSD_BEGIN in notice, "NOTICE lost its FSD50K marker"
    block = notice.split(FSD_BEGIN, 1)[-1].split("=== END", 1)[0]
    clips = [l for l in block.splitlines() if l.strip() and not l.startswith((" ", "(not filled yet"))]
    licences = [l for l in block.splitlines() if l.startswith("  Licence: ")]
    if "(not filled yet" in block or len(clips) != FSD_CLIPS_EXPECTED or len(licences) != len(clips):
        problems.setdefault("NOTICE", []).append(f"FSD50K CC BY credits: {len(clips)} of {FSD_CLIPS_EXPECTED}")
    return problems


def test_release_check_covers_both_language_pages():
    # Proves the scan reaches the generated pages: while repo_url is a placeholder they must be flagged.
    data = json.loads(read(ROOT / "tools/languages_data.json"))
    problems = release_problems()
    if PLACEHOLDER.search(data.get("repo_url", "")):
        assert "docs/languages.html" in problems
        assert "space/static/languages.html" in problems
    if any(l["stt"].get("status") == REMEASURE for l in data["languages"]):
        assert REMEASURE in problems.get("tools/languages_data.json", [])
        assert REMEASURE in problems.get("reports/BENCHMARK.md", [])


@pytest.mark.skipif(not RELEASE, reason="release check: set SUNBOL_RELEASE=1")
def test_release_has_no_placeholders_or_stale_numbers():
    problems = release_problems()
    assert not problems, "\n".join(f"{k}: {', '.join(v)}" for k, v in sorted(problems.items()))


# ---------------------------------------------------------------- legal round (CTO ruling, 3 Dec 2026)

CONTACT_FILES = ["SECURITY.md", "GOVERNANCE.md", "CODE_OF_CONDUCT.md", "space/static/index.html", "docs/consent-template.md"]


PRIVATE_REPORTING = "https://github.com/WhyInat1/sunbol/security/advisories/new"
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")


def test_contact_is_the_private_reporting_form():
    for name in CONTACT_FILES:
        text = read(ROOT / name)
        assert "{{CONTACT}}" not in text, f"{name}: the contact token is still there"
        assert "@gmail.com" not in text, f"{name}: use the private reporting form, not an address"
        assert not EMAIL.search(text), f"{name}: no email address; use the private reporting form"
    for name in ("SECURITY.md", "GOVERNANCE.md", "CODE_OF_CONDUCT.md", "space/static/index.html"):
        assert PRIVATE_REPORTING in read(ROOT / name), f"{name} must link the private reporting form"


def test_release_check_flags_the_contact_token():
    problems = release_problems()
    if "{{CONTACT}}" in read(ROOT / "SECURITY.md"):
        for name in CONTACT_FILES:
            assert "{{CONTACT}}" in problems.get(name, []), name


def test_funding_json_only_with_real_channels():
    f = ROOT / "funding.json"
    if not f.exists():
        return
    data = json.loads(read(f))
    assert data.get("funding", {}).get("channels"), "funding.json needs at least one real funding channel"
    assert data.get("funding", {}).get("plans"), "funding.json needs at least one plan"
    assert not PLACEHOLDER.search(read(f))


# Phrases the claims audit greps for: each one was false or out of date.
STALE_CLAIMS = [
    (r"Nothing GPL", "images and pip installs differ: say what is true for each"),
    (r"not used anywhere", "too broad"),
    (r"does not save it", "replaced by the privacy note"),
    (r"There is no telemetry|has no telemetry", "onnxruntime has telemetry; say Sunbol switches it off"),
    (r"num2words", "not a dependency of Sunbol"),
    (r"\bevery Indian language\b", "13 of 22 measured"),
    (r"We have asked AI4Bharat", "only with a date, once the email is actually sent"),
    # The CHANGES bullet title puts "**" and "(" between the two halves.
    (r"add no GPL component(?!\**\s*\(?apart from GCC runtime)", "say the GCC runtime exception"),
    (r"letter[- ]by[- ]letter", "the fallback is Sunbol's spelling rules, not letter by letter"),
]

ASKED = re.compile(r"\bwe (?:have )?asked\b[^.\n]*", re.I)
DATED = re.compile(r"\b20\d\d-\d\d-\d\d\b")


def test_we_asked_only_with_a_date():
    """'We have asked ...' / 'we asked ...' claims an action: allowed only with the date it happened."""
    hits = []
    for p in tracked_files():
        r = rel(p)
        if p == SELF or r.startswith(("tests/", "eval/")):
            continue
        for m in ASKED.finditer(read(p)):
            if re.match(r"we have asked", m.group(0), re.I) or not DATED.search(m.group(0)):
                hits.append(f"{r}: {m.group(0)[:80]!r}")
    assert not hits, "\n".join(hits)


def test_we_asked_check_catches_the_undated_forms():
    for bad in ("We have asked AI4Bharat how this applies to the released model.", "we asked AI4Bharat about it."):
        m = ASKED.search(bad)
        assert m and (re.match(r"we have asked", m.group(0), re.I) or not DATED.search(m.group(0))), bad
    ok = ASKED.search("We asked AI4Bharat on 2027-01-05 how this applies to the released model; no answer yet.")
    assert ok and DATED.search(ok.group(0))
    assert any(re.search(pat, "We have asked AI4Bharat how", re.I) for pat, _ in STALE_CLAIMS)
    assert any(re.search(pat, "- **Images add no GPL component.** The demo", re.I) for pat, _ in STALE_CLAIMS)
    assert not any(re.search(pat, "- **Images add no GPL component** (apart from GCC runtime libraries", re.I)
                   for pat, _ in STALE_CLAIMS)
    assert not any(re.search(pat, "images add no GPL component apart from GCC runtime libraries", re.I)
                   for pat, _ in STALE_CLAIMS)


def test_no_stale_claims_in_any_shipped_file():
    hits = []
    for p in tracked_files():
        r = rel(p)
        if p == SELF or r.startswith(("tests/", "eval/")):
            continue
        text = read(p)
        for pat, why in STALE_CLAIMS:
            for m in re.finditer(pat, text, re.I):
                hits.append(f"{r}: {m.group(0)!r} ({why})")
    assert not hits, "\n".join(hits)


def test_dataset_licences_are_not_presented_as_settled():
    for name in ("NOTICE", "MODEL_LICENSES.md"):
        flat = re.sub(r"\s+", " ", read(ROOT / name))
        demand = flat[flat.index("DEMAND") : flat.index("DEMAND") + 400]
        assert "CC BY-SA 3.0" in demand and "CC BY 4.0" in demand, f"{name}: DEMAND needs both stated licences"
        kath = flat[flat.index("Kathbath") : flat.index("Kathbath") + 500]
        assert "CC0" in kath and "CC BY 4.0" in kath and "strictest" in kath, f"{name}: Kathbath needs both labels"
        assert "CC0 and CC BY clips" in flat, f"{name}: FSD50K is CC0 and CC BY clips (versions per clip)"


A3_PRIVACY = (
    "**Does my audio leave my computer?** Sunbol itself sends no audio, text or usage data anywhere. It goes online only "
    "when you download a model. After that, transcribing a local file or making speech opens no network connections: an "
    "automated test on Linux watches every connection the process tries to open and expects none. One library Sunbol "
    "uses, onnxruntime, has built-in usage telemetry; Sunbol switches it off by setting `ORT_DISABLE_TELEMETRY=1` when it "
    "loads. If your own program imports onnxruntime before Sunbol, set that variable in the environment first (Sunbol "
    "warns you if it finds onnxruntime already loaded without it). Other software on your computer, and packages you add, "
    "are outside this promise."
)
A3_RESPONSIBLE = (
    "Audio made by Sunbol's text to speech is AI-generated, and Sunbol marks every file it makes: the WAV file's metadata "
    "says \"AI-generated synthetic speech (Sunbol)\", `sunbol serve` sends the header `X-Sunbol-Synthetic: true`, and "
    "Python and JavaScript speech results have `synthetic` set to true. Do not remove the mark. If you publish Sunbol-made "
    "speech that could be mistaken for a real person, say it is AI-generated. Do not use Sunbol to imitate a real person's "
    "voice without their permission, to deceive people, or for fraud. Sunbol has no voice cloning."
)
A3_YOURS = (
    "Sunbol claims no rights in your transcripts or in the audio it makes. You need the right to use the audio and text you "
    "give it: get consent before you record or transcribe other people, and follow the privacy and call-recording laws "
    "where you are."
)
A3_COMMERCIAL = (
    "**Can I use it in a commercial product?** Sunbol's code is MIT. Each model has its own licence, and every one of them "
    "allows commercial use; MODEL_LICENSES.md lists them, with provenance notes we are still checking. Read those licences "
    "yourself: this README is not legal advice."
)
A3_AFFILIATION = (
    "Sunbol is an independent project. It is not affiliated with or endorsed by AI4Bharat, OpenAI or Hugging Face; their "
    "names are used only to say which models and APIs Sunbol works with."
)
A6_SCOPE = (
    "This demo currently runs English only. Indian languages work when you run Sunbol on your own computer "
    "(see Status in the README)."
)
A6_FOOTER = [
    "<p><strong>Privacy.</strong> This demo is run by the Sunbol maintainer (contact: the private reporting form on the <a href=\"https://github.com/WhyInat1/sunbol/security/advisories/new\">Sunbol repository's Security tab</a>). It sends your audio or "
    "text to its own server only to make your result, and does not store or log the audio, the text or the result. To "
    "limit misuse it keeps a scrambled form of your IP address in memory for about a minute. Hugging Face, which hosts "
    "this page, keeps its own logs under its <a href=\"https://huggingface.co/privacy\">privacy policy</a>. Please do not "
    "upload other people's voices without their consent. For people 18 and over.</p>",
    "<p>Voices you hear here are AI-generated. This English demo uses Whisper for speech to text and Kokoro for the voice; "
    "Sunbol's Indian languages are built on AI4Bharat's IndicConformer and Indic Parler-TTS models. Sunbol is not "
    "affiliated with AI4Bharat, OpenAI or Hugging Face. To run it on your own computer, see the source code.</p>",
]
META_4B = (
    "Try Sunbol's English demo: speech to text and text to speech. Sunbol itself handles Indian languages and English on "
    "your own computer (22 Indian languages supported, 13 measured so far). Free and open source (MIT)."
)


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def test_readme_legal_sections():
    readme = _flat(read(ROOT / "README.md"))
    for block in (A3_PRIVACY, A3_RESPONSIBLE, A3_YOURS, A3_COMMERCIAL, A3_AFFILIATION):
        assert block in readme, block[:60]
    assert readme.index("## Your audio, your text, your responsibility") < readme.index("## Responsible use") < readme.index("## Credits and licence")
    assert "The Docker image reads WAV, MP3, FLAC and OGG/Opus. Convert M4A/AAC or WebM first, or run Sunbol with pip (`sunbol[whisper]`), which reads them." in readme


def test_governance_security_contributing_texts():
    gov = _flat(read(ROOT / "GOVERNANCE.md"))
    assert ("Sunbol's own images (the demo Space and the Docker image) add no GPL component apart from GCC runtime "
            "libraries (libgfortran in numpy, libgomp in ctranslate2), which those packages bundle under the GCC Runtime "
            "Library Exception; that exception lets programs use them without the GPL applying to those programs. The "
            "images leave out PyAV and ffmpeg, and carry the licence texts of the LGPL and GCC runtime libraries they "
            "include.") in gov
    assert ("in `--image` mode it fails on any GPL library that does not carry the GCC Runtime Library Exception, and on "
            "any library it does not know.") in gov
    notice = _flat(read(ROOT / "NOTICE"))
    assert ("Sunbol's demo Space and Docker image do not include PyAV or ffmpeg. They do include GCC runtime libraries "
            "bundled by numpy (libgfortran) and ctranslate2 (libgomp), licensed GPL-3.0-or-later with the GCC Runtime "
            "Library Exception 3.1. They carry the licence texts of the libraries they include in "
            "/usr/share/licenses/sunbol-thirdparty/.") in notice
    exc = read(ROOT / "licenses/sunbol-thirdparty/GCC-exception-3.1.txt")
    assert exc.startswith("GCC RUNTIME LIBRARY EXCEPTION\n\nVersion 3.1, 31 March 2009") and "2. No Weakening of GCC Copyleft." in exc
    src = _flat(read(ROOT / "licenses/sunbol-thirdparty/SOURCES.md"))
    assert "bundled inside the `soundfile` 0.14.0, `numpy` and `ctranslate2` wheels" in src
    assert "`GPL-3.0.txt`" in src and "`GCC-exception-3.1.txt`" in src
    for df in ("docker/Dockerfile", "space/Dockerfile"):
        text = read(ROOT / df)
        assert "cp /usr/share/common-licenses/GPL-3 /usr/share/licenses/sunbol-thirdparty/GPL-3.0.txt" in text, df
        assert "GCC-exception-3.1.txt" in text, df
    sec = _flat(read(ROOT / "SECURITY.md"))
    assert "switches off onnxruntime's built-in usage telemetry (`ORT_DISABLE_TELEMETRY=1`) when it loads" in sec
    assert "keeps a scrambled form of each visitor's IP address in memory for about a minute" in sec
    assert "uses only the address Hugging Face's proxy reports, not one a visitor can set" in sec
    con = _flat(read(ROOT / "CONTRIBUTING.md"))
    assert "- **Licences.** See GOVERNANCE.md, Licences." in con
    assert "## Sign your work (DCO)" in con and "## Data you share" in con
    rel_ = read(ROOT / "docs/RELEASING.md")
    assert "Sunbol contains no non-standard cryptography; it is published open source." in rel_
    checklist = rel_.split("## 5.", 1)[1].split("## 6.", 1)[0]
    first = [l for l in checklist.splitlines() if l.startswith("- ")][0]
    assert first == (
        "- 0.1.0a1 status: neither image has been built with Docker by the project yet. The checks below ran in a Python "
        "3.13 virtual environment installed with the Dockerfile's commands (the images use Python 3.12). The first real "
        "build is the demo Space build on Hugging Face: create the Space as private, confirm in its build log that "
        "`tools/image_guard.sh` and `python tools/licence_gate.py --image` passed and that SOURCES.md matches the wheels in "
        "the image, run the smoke test, and only then make the Space public."
    )
    assert "holds the LGPL, GPL-3.0 and GCC Runtime Library Exception texts and SOURCES.md." in checklist
    assert "(Create it private first; see the image checklist.)" in rel_.split("## 6.", 1)[1]
    assert "image checklist" in rel_.lower()
    hiw = _flat(read(ROOT / "docs/how-it-works.md"))
    assert "ORT_DISABLE_TELEMETRY=1" in hiw and "read_wav_info" in hiw


def test_space_page_legal_texts():
    html = _flat(read(ROOT / "space/static/index.html"))
    assert f'<meta name="description" content="{META_4B}">' in html
    for p in A6_FOOTER:
        assert p in html, p[:60]
    assert A6_SCOPE in html
    assert html.index(SPACE_LEDE) < html.index(A6_SCOPE)
    assert '<p class="sub ai-label" id="ai-label" hidden>AI-generated voice</p>' in html
    readme = read(ROOT / "space/README.md")
    assert "\nshort_description: Sunbol speech engine demo (English only for now)\n" in readme
    flat = _flat(readme)
    assert "This demo runs English only for now. Indian languages work when you run Sunbol on your own computer." in flat
    assert "See the privacy note at the bottom of the demo page." in flat
    assert A6_SCOPE in read(ROOT / "space/static/languages.html")


def _front_matter_models() -> list[str]:
    fm = read(ROOT / "space/README.md").split("---", 2)[1]
    m = re.search(r"^models:\n((?:- .+\n)+)", fm, re.M)
    assert m, "space/README.md front matter needs models:"
    return [l[2:].strip() for l in m.group(1).splitlines()]


def test_space_config_is_the_one_source():
    sys.path.insert(0, str(ROOT / "space"))
    import space_config

    cfg = space_config.load(str(ROOT / "space/space-config.json"))
    assert read(ROOT / "space/static/space-config.json") == read(ROOT / "space/space-config.json")
    start = read(ROOT / "space/start.sh")
    assert "space_config.py download-args /app/space-config.json" in start
    assert re.search(r'sunbol download "\$@"', start)
    assert not re.search(r"sunbol download [a-z]{2}\b", start), "no hard-coded languages in start.sh"
    assert space_config.download_args(cfg) == cfg["languages"] + (["--studio"] if "studio" in cfg["voices"] else [])
    df = read(ROOT / "space/Dockerfile")
    assert "space_config.py space-config.json" in df
    app = read(ROOT / "space/static/app.js")
    assert 'el.ttsLang.value = "hi"' not in app and "space-config.json" in app


def test_space_readme_models_match_the_download_set():
    """L30: models: lists exactly the Hugging Face repos the Space's download set fetches."""
    models_json = ROOT / "python/sunbol/data/models.json"
    if not models_json.exists():
        pytest.skip("python/sunbol is not on this branch (runs on the merged tree)")
    sys.path.insert(0, str(ROOT / "python"))
    sys.path.insert(0, str(ROOT / "space"))
    from sunbol.cli import models_for  # noqa: E402
    import space_config

    cfg = space_config.load(str(ROOT / "space/space-config.json"))
    ids: list[str] = []
    for lang in cfg["languages"]:
        for mid in models_for(lang, "studio" in cfg["voices"]):
            if mid not in ids:
                ids.append(mid)
    catalogue = json.loads(read(models_json))["models"]
    repos = []
    for mid in ids:
        m = re.search(r"huggingface\.co/([\w.-]+/[\w.-]+)@", catalogue[mid]["source"])
        if m and m.group(1) not in repos:
            repos.append(m.group(1))
    assert sorted(_front_matter_models()) == sorted(repos)


def test_images_switch_telemetry_off_and_leave_out_pyav():
    for name in ("space/Dockerfile", "docker/Dockerfile"):
        df = read(ROOT / name)
        assert "ORT_DISABLE_TELEMETRY=1" in df, name
        assert "--no-deps faster-whisper==1.2.1" in df, name
        assert "image_guard.sh" in df, name
        assert "/usr/share/doc/sunbol" in df and "/usr/share/licenses/sunbol-thirdparty" in df, name
        assert not re.search(r"sunbol-0\.1\.0a1-py3-none-any\.whl\[[^\]]*whisper", df), name
        code = "\n".join(l for l in df.splitlines() if not l.lstrip().startswith("#"))
        assert "ffmpeg" not in code and "apt-get" not in code, f"{name}: no ffmpeg or system packages added"
    assert "Do not publish this image to a registry until docs/RELEASING.md's image checklist passes." in read(ROOT / "docker/Dockerfile")
    req = read(ROOT / "space/requirements.txt")
    assert "whisper]" not in req and not re.search(r"^av\b", req, re.M)
    assert "export ORT_DISABLE_TELEMETRY=1" in read(ROOT / "space/start.sh")
    assert "--trusted-proxies 1" in read(ROOT / "space/start.sh")
    guard = read(ROOT / "tools/image_guard.sh")
    for needle in ("find_spec('av')", "command -v ffmpeg", "*x264*", "*x265*", "libpostproc*", "libav*", "--image"):
        assert needle in guard, needle


# ---------------------------------------------------------------- real-model test layout

def test_tts_models_file_never_loads_the_studio_voice():
    """Studio-voice tests live in their own file, run in their own process: in one pytest process with Kokoro and
    the speech-to-text engines they pass the 6 GB limit. No test function in test_tts_models.py may mention the
    studio voice, and the file may not import sunbol.tts.parler."""
    import ast

    src = read(ROOT / "tests" / "test_tts_models.py")
    tree = ast.parse(src)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            if any(n and ("sunbol.tts.parler" in n or n == "parler" or n.startswith("parler_tts")) for n in names) or \
                    (isinstance(node, ast.ImportFrom) and node.module == "sunbol.tts" and any(a.name == "parler" for a in node.names)):
                bad.append(f"line {node.lineno}: imports the Parler module")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            seg = "\n".join(src.splitlines()[min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1:node.end_lineno])
            if "studio" in seg.lower() or "sunbol.tts.parler" in seg:
                bad.append(f"{node.name} mentions the studio voice")
    assert not bad, bad
    studio = read(ROOT / "tests" / "test_tts_studio_models.py")
    assert "def test_studio_round_trip_sequential" in studio
