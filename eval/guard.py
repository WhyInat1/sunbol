"""Run one eval command under the machine rules (v0.1 spec section 1):
nice 19, the whole process tree killed above a memory limit (default 6 GB
RSS), a wall-clock limit (default 90 min), and a `.done` marker written only
when the command finishes with exit code 0.

  python -m eval.guard --done logs/natural.done -- python3 -m eval.run_natural
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def _children() -> Dict[int, List[int]]:
    kids: Dict[int, List[int]] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat", "rb") as f:
                stat = f.read().decode("utf-8", "replace")
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d))
    return kids


def tree_rss(pid: int) -> int:
    """Resident memory (bytes) of `pid` and all its descendants."""
    kids = _children()
    todo, total = [pid], 0
    while todo:
        p = todo.pop()
        try:
            with open(f"/proc/{p}/statm") as f:
                total += int(f.read().split()[1]) * PAGE
        except (OSError, ValueError, IndexError):
            pass
        todo += kids.get(p, [])
    return total


def run(cmd: List[str], *, mem_bytes: int, minutes: float, done: Path = None, poll: float = 1.0) -> int:
    proc = subprocess.Popen(cmd, preexec_fn=lambda: (os.setpgrp(), os.nice(19)))
    t_end = time.time() + minutes * 60
    reason = None
    peak = 0
    while True:
        rc = proc.poll()
        if rc is not None:
            break
        rss = tree_rss(proc.pid)
        peak = max(peak, rss)
        if rss > mem_bytes:
            reason = f"memory {rss / 1e9:.2f} GB > {mem_bytes / 1e9:.2f} GB"
        elif time.time() > t_end:
            reason = f"time limit {minutes:g} min"
        if reason:
            print(f"[guard] killing process group: {reason}", file=sys.stderr, flush=True)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            print(f"[guard] peak_tree_rss_kb={peak // 1024} rc=137", file=sys.stderr, flush=True)
            return 137
        time.sleep(poll)
    print(f"[guard] peak_tree_rss_kb={peak // 1024} rc={rc}", file=sys.stderr, flush=True)
    if rc == 0 and done is not None:
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    return rc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mem-gb", type=float, default=6.0)
    p.add_argument("--minutes", type=float, default=90.0)
    p.add_argument("--done", help="write this marker file when the command exits 0")
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        p.error("give a command after --")
    return run(cmd, mem_bytes=int(a.mem_gb * 1e9), minutes=a.minutes, done=Path(a.done) if a.done else None)


if __name__ == "__main__":
    sys.exit(main())
