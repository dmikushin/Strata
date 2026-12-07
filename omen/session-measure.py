"""Measure what saving and restoring a long Strata conversation to disk costs in RAM and time.

Why this exists: RAM parking was enabled on omen with a 6 GiB budget and the kernel OOM-killed the
engine at 07:48 on 2026-10-14, while a 172,631-token conversation was being captured on top of 4.55 GB
already parked (RSS 58.7 of 62.6 GB). The engine's session files are the candidate SSD tier, but the
docs mention a RAM preflight before SAVE, so the snapshot may be assembled in RAM before it is written.
That is decided here by sampling, not assumed: the 6 GiB budget was an assumption and it ended in OOM.

Each phase is bracketed by a 50 ms sampler of the engine's VmRSS and the host's MemAvailable, so the
report gives the PEAK above the phase's baseline, not a before/after difference that would miss a
transient.

  omen-session-measure.py TOKENS     e.g. 4000 for the cheap self-check, 170000 for the real run
"""
import json
import pathlib
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROUTER = "http://127.0.0.1:11434/v1/chat/completions"
ENGINE = "http://127.0.0.1:8098"
OUT = pathlib.Path("/opt/strata-omen/logs/session-measure.jsonl")
TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
# Calibrated by the 4K self-check: each record below is ~23 tokens. Corrected from prompt_tokens anyway.
TOKENS_PER_RECORD = 23


def engine_pid():
    out = subprocess.run(["ps", "-C", "strata", "-o", "pid="], capture_output=True, text=True).stdout.split()
    if len(out) != 1:
        raise SystemExit(f"expected exactly one strata process, found {out}")
    return int(out[0])


def rss_kib(pid):
    for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])


def avail_kib():
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])


class Sampler:
    """Background 50 ms sampling of engine RSS and host MemAvailable, with named phase windows."""

    def __init__(self, pid):
        self.pid, self.rows, self.stop = pid, [], False
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while not self.stop:
            self.rows.append((time.monotonic(), rss_kib(self.pid), avail_kib()))
            time.sleep(0.05)

    def window(self, start, end):
        rows = [r for r in self.rows if start <= r[0] <= end]
        before = [r for r in self.rows if r[0] < start][-5:]
        base_rss = min(r[1] for r in before) if before else rows[0][1]
        base_avail = max(r[2] for r in before) if before else rows[0][2]
        return {
            "samples": len(rows),
            "rss_base_gib": round(base_rss / 1048576, 3),
            "rss_peak_gib": round(max(r[1] for r in rows) / 1048576, 3),
            "rss_peak_over_base_gib": round((max(r[1] for r in rows) - base_rss) / 1048576, 3),
            "avail_base_gib": round(base_avail / 1048576, 3),
            "avail_min_gib": round(min(r[2] for r in rows) / 1048576, 3),
            "avail_drop_gib": round((base_avail - min(r[2] for r in rows)) / 1048576, 3),
        }


def post(url, body, timeout=3600):
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
    for _ in range(240):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")
            if error.code == 503 and "loading" in detail:
                time.sleep(float(error.headers.get("Retry-After") or 5))
                continue
            raise SystemExit(f"HTTP {error.code} from {url}: {detail[:400]}")
    raise SystemExit("the model never became ready")


def chat(messages, max_tokens):
    answer = post(ROUTER, {"model": "strata", "stream": False, "max_tokens": max_tokens,
                           "temperature": 0, "messages": messages})
    timings = answer.get("timings") or {}
    text = answer["choices"][0]["message"].get("content") or ""
    return text, timings


def long_prompt(tokens):
    rng = random.Random()                                  # unseeded: nothing cached can match it
    tag = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=10))
    lines = [f"Record {i} [{tag}]: key-{rng.randrange(10**8):08d} maps to value {rng.randrange(10**6)}."
             for i in range(tokens // TOKENS_PER_RECORD)]
    return "\n".join(lines) + "\n\nHow many records are listed above? Answer with the number only."


def main():
    pid = engine_pid() if subprocess.run(["pgrep", "-x", "strata"], capture_output=True).returncode == 0 else None
    if pid is None:                                        # cold: one tiny request through the router loads it
        chat([{"role": "user", "content": "Reply with OK."}], 4)
        pid = engine_pid()
    sampler = Sampler(pid)
    time.sleep(1)
    result = {"target_tokens": TOKENS, "at": time.strftime("%Y-%m-%d %H:%M:%S")}

    messages = [{"role": "user", "content": long_prompt(TOKENS)}]
    t0 = time.monotonic()
    answer, timings = chat(messages, 16)
    result["long"] = {"prompt_n": timings.get("prompt_n"), "cache_n": timings.get("cache_n"),
                      "prompt_ms": timings.get("prompt_ms"), "answer": answer.strip()[:40],
                      **sampler.window(t0, time.monotonic())}

    name = f"probe-{TOKENS}.bin"
    t0 = time.monotonic()
    saved = post(f"{ENGINE}/slots/0?action=save", {"filename": name})
    result["save"] = {"response": saved, **sampler.window(t0, time.monotonic() + 0.5)}
    time.sleep(1)
    result["file_bytes"] = pathlib.Path(f"/opt/strata-omen/sessions/{name}").stat().st_size

    # Replace the live conversation with an unrelated one, as another dario session would.
    other, other_t = chat([{"role": "user", "content": "Name three colours. Be brief."}], 24)
    result["switch"] = {"prompt_n": other_t.get("prompt_n"), "cache_n": other_t.get("cache_n")}

    t0 = time.monotonic()
    restored = post(f"{ENGINE}/slots/0?action=restore", {"filename": name})
    result["restore"] = {"response": restored, **sampler.window(t0, time.monotonic() + 0.5)}

    # The follow-up continues the restored conversation: the engine should read only the new tail.
    follow = messages + [{"role": "assistant", "content": answer},
                         {"role": "user", "content": "Repeat that number once more."}]
    t0 = time.monotonic()
    answer2, t2 = chat(follow, 16)
    result["follow_up"] = {"prompt_n": t2.get("prompt_n"), "cache_n": t2.get("cache_n"),
                           "prompt_ms": t2.get("prompt_ms"), "answer": answer2.strip()[:40],
                           **sampler.window(t0, time.monotonic())}

    sampler.stop = True
    with OUT.open("a") as log:
        log.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
