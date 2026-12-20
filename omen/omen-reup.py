#!/usr/bin/env python3
"""Bring the model back when the router has given up on it.

ollama-dflash-router restarts a backend that answered /health 503 after it was healthy at most
RESTART_LIMIT (3) times per RESTART_WINDOW (15 min); after that every request is answered with
backend_failed until the window clears, and the reload happens only when a request arrives after
the window. When the engine crash-loops on a bad request that leaves the model down for up to
15 minutes.

omen-reup.timer runs this every 30 s. It reads the router's journal for the last few minutes:
if the newest of "strata: refused" and "warmed up" is a refusal, the router has argued itself out
of loading the backend and nothing but a fresh resolver will help, so the router unit is
restarted (systemd clears its in-memory restart budget). At most one restart per minute.

Usage:
    omen-reup.py            one pass (what the timer runs)
    omen-reup.py --check    print the decision and the matched journal lines, change nothing
"""
import argparse
import subprocess
import sys
import time

UNIT = "omen-router"
TIMER_STAMP = "/run/omen-reup.stamp"
MIN_INTERVAL = 60.0
WINDOW_MIN = 6


def journal_text(minutes: int) -> str:
    return subprocess.run(
        ["journalctl", "-u", UNIT, "--since", f"{minutes} min ago", "--no-pager", "-o", "cat"],
        capture_output=True, text=True, check=False).stdout


def decide(text: str) -> str:
    """'refused' when a refusal is newer than any successful start, else 'ok'."""
    last_refused = last_ok = -1
    for i, line in enumerate(text.splitlines()):
        if "strata: refused" in line or "the engine reported itself unavailable" in line:
            last_refused = i
        elif "warmed up" in line or "backend is healthy" in line:
            last_ok = i
    if last_refused >= 0 and last_refused > last_ok:
        return "refused"
    return "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="decide and print, change nothing")
    args = ap.parse_args()

    text = journal_text(WINDOW_MIN)
    verdict = decide(text)
    if args.check:
        print(f"verdict: {verdict}")
        for line in text.splitlines():
            if "refused" in line or "warmed up" in line or "backend is healthy" in line:
                print("  " + line[:200])
        return 0
    if verdict != "refused":
        return 0
    try:
        last = float(open(TIMER_STAMP).read())
    except (OSError, ValueError):
        last = 0.0
    if time.time() - last < MIN_INTERVAL:
        return 0
    res = subprocess.run(["systemctl", "restart", UNIT], capture_output=True, text=True)
    print(f"omen-reup: router had refused the backend; restarting {UNIT}: rc={res.returncode} "
          f"{res.stderr.strip()}", flush=True)
    open(TIMER_STAMP, "w").write(str(time.time()))
    return 0 if res.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
