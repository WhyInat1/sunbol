"""Rules the eval area must keep: no withdrawn speed wording, no audio or
Kathbath/MUCS text in git, data folder outside the repo, guard behaviour,
derived-audio helpers. No models, no network."""
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from eval import _derive, guard  # noqa: E402
from eval._io import MANIFEST_DIR, REPO_ROOT, SR  # noqa: E402

GOV = re.compile(r"""speed["']?\s*[=:]\s*\\?["']?auto\b|--speed[= ]auto""", re.I)  # v0.1 spec §3


def eval_files():
    out = [p for p in (REPO_ROOT / "eval").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    out += sorted((REPO_ROOT / "tests").glob("test_eval_*.py")) + sorted((REPO_ROOT / "tests").glob("test_noise_*.py"))
    return out


def test_no_withdrawn_speed_auto_wording_in_eval_area():
    hits = []
    for p in eval_files():
        text = p.read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            if GOV.search(line) and "GOV = re.compile" not in line:
                hits.append(f"{p.relative_to(REPO_ROOT)}:{i}: {line.strip()}")
    assert not hits, hits


def test_no_audio_or_archives_in_eval_area():
    bad = [p for p in eval_files() if p.suffix.lower() in (".wav", ".flac", ".m4a", ".mp3", ".zip", ".tar", ".gz",
                                                           ".jsonl")]
    assert not bad, bad


def test_manifests_carry_no_kathbath_or_mucs_text():
    for name in ("kathbath.json", "mucs.json"):
        p = MANIFEST_DIR / name
        if not p.exists():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        for rel, e in doc.get("files", {}).items():
            assert not {"text", "ref", "transcript", "hyp"} & set(e), (name, rel)
        # no Indic script anywhere in these manifests (ids and hashes only)
        assert not re.search(r"[ऀ-෿]", p.read_text(encoding="utf-8")), name


def test_manifests_are_valid_and_pinned():
    for p in sorted(MANIFEST_DIR.glob("*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        for rel, e in doc.get("files", {}).items():
            assert re.fullmatch(r"[0-9a-f]{64}", e["sha256"]), (p.name, rel)
            assert not rel.startswith("/") and ".." not in rel.split("/"), (p.name, rel)


def test_eval_gitignore_blocks_audio():
    gi = (REPO_ROOT / "eval" / ".gitignore").read_text()
    for pat in ("*.wav", "*.m4a", "*.zip", "*.jsonl", "*.part"):
        assert pat in gi


# ---------------------------------------------------------------- guard
def test_guard_writes_done_marker_on_success(tmp_path):
    done = tmp_path / "x.done"
    rc = guard.run([sys.executable, "-c", "print('ok')"], mem_bytes=6 * 10 ** 9, minutes=1, done=done, poll=0.05)
    assert rc == 0 and done.exists()


def test_guard_no_marker_on_failure(tmp_path):
    done = tmp_path / "x.done"
    rc = guard.run([sys.executable, "-c", "raise SystemExit(3)"], mem_bytes=6 * 10 ** 9, minutes=1, done=done,
                   poll=0.05)
    assert rc == 3 and not done.exists()


def test_guard_kills_tree_above_memory_limit(tmp_path):
    code = "import time\nb = bytearray(300 * 1024 * 1024)\nfor i in range(0, len(b), 4096): b[i] = 1\ntime.sleep(30)"
    rc = guard.run([sys.executable, "-c", code], mem_bytes=100 * 10 ** 6, minutes=1, done=tmp_path / "d", poll=0.1)
    assert rc == 137 and not (tmp_path / "d").exists()


def test_guard_time_limit(tmp_path):
    rc = guard.run([sys.executable, "-c", "import time; time.sleep(30)"], mem_bytes=6 * 10 ** 9, minutes=0.01,
                   poll=0.05)
    assert rc == 137


def test_guard_runs_child_at_nice_19(tmp_path):
    out = tmp_path / "nice.txt"
    guard.run([sys.executable, "-c", f"import os; open({str(out)!r}, 'w').write(str(os.nice(0)))"],
              mem_bytes=6 * 10 ** 9, minutes=1, poll=0.05)
    assert int(out.read_text()) == 19


# ---------------------------------------------------------------- derived audio helpers
@pytest.mark.parametrize("f,chain", [(2.0, "atempo=2"), (2.5, "atempo=2,atempo=1.25"), (4.0, "atempo=2,atempo=2"),
                                     (3.0, "atempo=2,atempo=1.5")])
def test_atempo_chain(f, chain):
    assert _derive.atempo_chain(f) == chain


def test_resampled_speedup_length_and_pitch():
    t = np.arange(SR * 2) / SR
    x = np.sin(2 * np.pi * 200 * t).astype(np.float32)
    y = _derive.resampled(x, 2.5)
    assert abs(len(y) - len(x) / 2.5) <= 2
    spec = np.abs(np.fft.rfft(y))
    peak = np.argmax(spec) * SR / len(y)
    assert peak == pytest.approx(500, abs=5)  # pitch rises with the speed


def test_pad_trim():
    x = np.ones(SR, np.float32)
    y = _derive.pad_trim(x, lead_pad=0.1, tail_pad=0.2, cut_lead=0.05)
    assert len(y) == int(0.1 * SR) + SR - int(0.05 * SR) + int(0.2 * SR)
    assert y[0] == 0 and y[int(0.1 * SR)] == 1


def test_stretched_keeps_pitch(tmp_path):
    import shutil
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not available")
    from eval._io import write_wav
    t = np.arange(SR * 2) / SR
    write_wav(tmp_path / "s.wav", (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32))
    y = _derive.stretched(tmp_path / "s.wav", 2.0)
    assert abs(len(y) - SR) < SR * 0.05
    peak = np.argmax(np.abs(np.fft.rfft(y))) * SR / len(y)
    assert peak == pytest.approx(300, abs=10)


def test_runner_clis_show_help():
    for mod in ("run_noise", "run_noise_real", "run_natural", "run_mucs", "run_edge_jitter", "run_speed_given",
                "make_noise_set", "noise_tables", "gates", "fetch_fleurs", "fetch_kathbath", "fetch_noise",
                "fetch_mucs", "guard"):
        r = subprocess.run([sys.executable, "-m", f"eval.{mod}", "--help"], cwd=REPO_ROOT, capture_output=True,
                           text=True, timeout=60)
        assert r.returncode == 0, (mod, r.stderr[-500:])


def test_run_noise_real_help_has_no_speed_auto_default():
    r = subprocess.run([sys.executable, "-m", "eval.run_noise_real", "--help"], cwd=REPO_ROOT, capture_output=True,
                       text=True, timeout=60)
    assert "default pinned,auto" in r.stdout.replace("\n", " ").replace("  ", " ")


# ---------------------------------------------------------------- L34 onnxruntime telemetry
ORT_IMPORT = re.compile(r"^\s*(import\s+onnxruntime|from\s+onnxruntime\b)|import_module\(\s*['\"]onnxruntime", re.M)
ORT_GUARD = re.compile(r"ORT_DISABLE_TELEMETRY|^\s*import\s+sunbol\b|^\s*from\s+sunbol\b", re.M)


def ort_violations(files, package_guarded=()):
    """Files that import onnxruntime without first setting ORT_DISABLE_TELEMETRY (or importing sunbol,
    which sets it). Files inside a package whose __init__ sets the variable count as guarded."""
    bad = []
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        m = ORT_IMPORT.search(text)
        if not m:
            continue
        if any(Path(g) in p.parents for g in package_guarded):
            continue
        g = ORT_GUARD.search(text)
        if not g or g.start() > m.start():
            bad.append(str(p))
    return bad


def test_eval_package_disables_onnxruntime_telemetry_first():
    init = (REPO_ROOT / "eval" / "__init__.py").read_text()
    assert 'setdefault("ORT_DISABLE_TELEMETRY", "1")' in init
    r = subprocess.run([sys.executable, "-c", "import os; os.environ.pop('ORT_DISABLE_TELEMETRY', None); "
                        "import eval.run_natural, sys; print(os.environ.get('ORT_DISABLE_TELEMETRY'), "
                        "'onnxruntime' in sys.modules)"], cwd=REPO_ROOT, capture_output=True, text=True,
                       timeout=60, env={k: v for k, v in __import__("os").environ.items()
                                        if k != "ORT_DISABLE_TELEMETRY"})
    assert r.stdout.split() == ["1", "False"], r.stderr[-400:]


def test_no_eval_or_tools_file_imports_onnxruntime_unguarded():
    files = [p for p in (REPO_ROOT / "eval").rglob("*.py")]
    if (REPO_ROOT / "tools").is_dir():
        files += [p for p in (REPO_ROOT / "tools").rglob("*.py")]
    # eval/ is guarded by its package __init__; tools/ files must guard themselves
    assert not ort_violations(files, package_guarded=[REPO_ROOT / "eval"])
    assert not ort_violations([p for p in files if "tools" in p.parts])


def test_ort_violation_detector_catches_unguarded_import(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import numpy\nimport onnxruntime as ort\n")
    late = tmp_path / "late.py"
    late.write_text("from onnxruntime import InferenceSession\nimport os\nos.environ['ORT_DISABLE_TELEMETRY'] = '1'\n")
    good = tmp_path / "good.py"
    good.write_text("import os\nos.environ.setdefault('ORT_DISABLE_TELEMETRY', '1')\nimport onnxruntime\n")
    via = tmp_path / "via_sunbol.py"
    via.write_text("import sunbol\nimport onnxruntime\n")
    assert sorted(ort_violations([bad, late, good, via])) == sorted([str(bad), str(late)])
