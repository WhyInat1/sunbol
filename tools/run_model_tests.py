"""Run test files one per process, each under the memory guard (eval/guard.py: nice 19, whole process tree
killed above --mem-gb, wall-clock limit), one after another, never two at once. No test is deselected: this
runner passes no -k / --deselect option, and any "deselected" count pytest reports is printed in the report.

  python tools/run_model_tests.py --log-dir <dir> [tests/test_pipeline.py ...]   (default: every tests/test_*.py)

Each file's line: exit code, pytest summary, peak resident memory of the whole tree (sampled every second).
Needs SUNBOL_TEST_HOME (model cache) for the real-model tests; without it they skip.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIN_FREE = 3 * 1024 ** 3


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("files", nargs="*")
    p.add_argument("--log-dir", required=True)
    p.add_argument("--mem-gb", type=float, default=6.0)
    p.add_argument("--minutes", type=float, default=90.0)
    p.add_argument("--no-clean", action="store_true", help="leave /tmp/pytest-of-root alone (when run inside pytest)")
    a = p.parse_args(argv)
    files = [Path(f) for f in a.files] or sorted((ROOT / "tests").glob("test_*.py"))
    logs = Path(a.log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    report, worst = [], 0
    print("deselections: none (this runner passes no -k or --deselect)", flush=True)
    for f in files:
        free = shutil.disk_usage(logs).free
        if free < MIN_FREE:
            print(f"STOP: {free / 1e9:.1f} GB free, need 3 GB", flush=True)
            return 8
        if not a.no_clean:
            shutil.rmtree("/tmp/pytest-of-root", ignore_errors=True)
        log = logs / f"{f.stem}.log"
        cmd = [sys.executable, "-m", "eval.guard", "--mem-gb", str(a.mem_gb), "--minutes", str(a.minutes), "--",
               sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", str(f)]
        t0 = time.time()
        with open(log, "w") as fh:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        text = log.read_text(errors="replace")
        summ = [l for l in text.splitlines() if re.search(r"\d+ (passed|failed|skipped|error|deselected)", l)]
        peak = re.findall(r"peak_tree_rss_kb=(\d+)", text)
        row = {"file": f.name, "rc": rc, "summary": summ[-1].strip("= ") if summ else "", "wall_s": round(time.time() - t0),
               "peak_tree_rss_kb": int(peak[-1]) if peak else None,
               "deselected": bool(summ and "deselected" in summ[-1])}
        report.append(row)
        worst = worst or (rc != 0)
        print(f"{f.stem} rc={rc} :: {row['summary']} :: peak {row['peak_tree_rss_kb']} kB :: {row['wall_s']} s"
              + ("  DESELECTED TESTS" if row["deselected"] else ""), flush=True)
    if not a.no_clean:
        shutil.rmtree("/tmp/pytest-of-root", ignore_errors=True)
    (logs / "report.json").write_text(json.dumps(report, indent=1))
    return 1 if worst else 0


if __name__ == "__main__":
    sys.exit(main())
