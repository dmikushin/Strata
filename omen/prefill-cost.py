"""How much of omen/strata's working time goes to re-reading prompts that a cache could have served.

Reads the engine's own per-request lines:
  strata serve: prompt N tokens = R reused + X read in T ms (...), G generated in D ms (...)
and splits the log into engine runs at each "engine started" line.

MEASURED, per run: requests, prompt tokens read vs reused, total prefill time vs generation time.

ESTIMATED (and labelled so): what ideal reuse would have saved. The log carries no conversation id,
so each request is matched to the most recent earlier request whose prompt is SHORTER and within
GROW tokens of it - a conversation that grew by one turn. Such a request could have reused that
earlier prompt plus its generated tokens; the time saved is that many tokens at the request's own
measured prefill rate. Requests with no such predecessor are counted as not reusable. This is a
heuristic: it can pair two different conversations of similar size (overstating) and it misses a
conversation that shrank after compaction (understating).
"""
import re
import sys

LOG = sys.argv[1] if len(sys.argv) > 1 else "/opt/strata-omen/logs/context/engine-262144.log"
GROW = 20000
LINE = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of \d+)? read in ([\d.]+) ms"
                  r".*?, (\d+) generated in ([\d.]+) ms")

runs, current = [], None
for raw in open(LOG, errors="replace"):
    if "engine started:" in raw:
        current = {"started": raw[9:28], "args": raw.split("engine started:")[1].strip(), "reqs": []}
        runs.append(current)
        continue
    m = LINE.search(raw)
    if m and current is not None:
        n, reused, read, pms, gen, gms = m.groups()
        current["reqs"].append((int(n), int(reused), int(read), float(pms), int(gen), float(gms)))

for run in runs:
    reqs = run["reqs"]
    if len(reqs) < 5:
        continue
    pc = re.search(r"--prompt-cache (\d+)", run["args"]).group(1)
    park = re.search(r"--conversation-cache-mib (\d+)", run["args"])
    prompt = sum(r[0] for r in reqs)
    reused = sum(r[1] for r in reqs)
    pre_s = sum(r[3] for r in reqs) / 1000
    gen_s = sum(r[5] for r in reqs) / 1000

    saved_s, reusable = 0.0, 0
    for i, (n, _, read, pms, gen, _) in enumerate(reqs):
        for p in reversed(reqs[:i]):
            if p[0] < n <= p[0] + GROW:
                could = min(p[0] + p[4], n)               # earlier prompt + its answer
                rate = read / (pms / 1000) if pms else 0
                saved_s += max(0, could - reqs[i][1]) / rate if rate else 0
                reusable += 1
                break

    print(f"run {run['started']}  --prompt-cache {pc}  parking {park.group(1) if park else 'off'}")
    print(f"  requests {len(reqs)}, prompt tokens {prompt:,}, reused {reused:,} ({100 * reused / prompt:.1f}%)")
    print(f"  time: prefill {pre_s / 60:.1f} min, generation {gen_s / 60:.1f} min "
          f"-> prefill is {100 * pre_s / (pre_s + gen_s):.0f}% of engine busy time")
    print(f"  ESTIMATE: {reusable} requests look like the next turn of an earlier one; ideal reuse would "
          f"have saved ~{saved_s / 60:.1f} min of prefill ({100 * saved_s / (pre_s + gen_s):.0f}% of busy time)")
    big = [r for r in reqs if r[0] >= 120000]
    if big:
        print(f"  long requests (>=120K): {len(big)}, mean prefill {sum(r[3] for r in big) / len(big) / 1000:.0f} s, "
              f"mean generation {sum(r[5] for r in big) / len(big) / 1000:.0f} s")
