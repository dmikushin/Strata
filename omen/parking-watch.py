"""Sample omen's conversation-cache metrics alongside memory, one JSON line per sample.

Answers two questions from REAL traffic rather than estimates: how many bytes one parked conversation
costs at a given length (bytes / parked / last_tokens), and whether prefix reuse actually rises once
parking is on (requests_reused, reused_tokens against prompt_tokens). MemAvailable and the engine's RSS
are logged with each sample so the budget is judged against the headroom it really leaves.

Fixed sample count, not an open-ended wait: this observes, it does not wait for anything to get better.
"""
import json
import pathlib
import subprocess
import sys
import time
import urllib.request

OUT = pathlib.Path("/opt/strata-omen/logs/parking-watch.jsonl")
SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 240
EVERY = 15


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return json.load(r)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def mem_available_gib():
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / 1048576, 2)


def engine_rss_gib():
    out = subprocess.run(["ps", "-C", "strata", "-o", "rss="], capture_output=True, text=True).stdout.split()
    return round(sum(int(x) for x in out) / 1048576, 2) if out else None


with OUT.open("a") as log:
    for _ in range(SAMPLES):
        metrics = get("http://127.0.0.1:8098/metrics")
        status = get("http://127.0.0.1:8098/v1/status")
        row = {
            "at": time.strftime("%H:%M:%S"),
            "mem_available_gib": mem_available_gib(),
            "engine_rss_gib": engine_rss_gib(),
            "in_flight": (status.get("activity") or {}).get("in_flight"),
            "cache": metrics.get("conversation_cache", metrics.get("error")),
        }
        log.write(json.dumps(row) + "\n")
        log.flush()
        time.sleep(EVERY)
