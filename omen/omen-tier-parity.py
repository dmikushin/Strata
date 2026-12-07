"""Is a conversation brought back from a session file EXACTLY the conversation that was saved?

A wrong restore does not crash: it produces fluent text from the wrong state. So the check is the answer
itself, greedy (temperature 0), from ONE state reached two ways:

  1. conversation A (~28K tokens), then its follow-up F                    -> the engine holds state S
  2. SAVE S to a file (the slot API: the same SAVE the disk tier issues)
  3. the next follow-up G, from S as it stands                              -> X_live
  4. RESTORE S from the file
  5. the same G again, from the restored S                                  -> X_restored

  pass: X_live == X_restored character for character, and both read the same number of fresh tokens.

The first version of this test compared different states: its "restored" file had been saved AFTER the live
follow-up, so the two paths read 22 and 5 fresh tokens and greedy decoding drifted apart after ~70 tokens.
That said nothing about the restore. Here both paths start from S and must read the same tail.

Run through the router (its idle watchdog sees the traffic) while nothing else uses the model.
"""
import json
import random
import sys
import time
import urllib.error
import urllib.request

ROUTER = "http://127.0.0.1:11434/v1/chat/completions"
ENGINE = "http://127.0.0.1:8098"
RECORDS = 850            # ~33.5 tokens per record (calibrated 2026-10-14): ~28K tokens


def post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
    for _ in range(240):
        try:
            with urllib.request.urlopen(request, timeout=3600) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")
            if error.code == 503 and "loading" in detail:
                time.sleep(float(error.headers.get("Retry-After") or 5))
                continue
            raise SystemExit(f"HTTP {error.code} from {url}: {detail[:400]}")
    raise SystemExit("the model never became ready")


def chat(messages, max_tokens=160):
    answer = post(ROUTER, {"model": "strata", "stream": False, "temperature": 0, "max_tokens": max_tokens,
                           "messages": messages})
    m = answer["choices"][0]["message"]
    t = answer.get("timings") or {}
    return (m.get("reasoning_content") or "") + "|" + (m.get("content") or ""), m.get("content") or "", t


def main():
    rng = random.Random()
    doc = "\n".join(f"Entry {i}: code-{rng.randrange(10**8):08d} weighs {rng.randrange(1000)} kg."
                    for i in range(RECORDS))
    a = [{"role": "user", "content": doc + "\n\nWhich entry is the heaviest? Name it."}]
    _, ra, t = chat(a)
    print(f"A: prompt {t.get('prompt_n')}, reused {t.get('cache_n')}")
    f = a + [{"role": "assistant", "content": ra}, {"role": "user", "content": "And the lightest?"}]
    _, rf, t = chat(f)
    print(f"F: prompt {t.get('prompt_n')}, reused {t.get('cache_n')}")

    saved = post(f"{ENGINE}/slots/0?action=save", {"filename": "parity-state.bin"})
    print(f"SAVE S: {saved['n_saved']} tokens, {saved['n_written']} bytes, {saved['timings']['save_ms']} ms")

    g = f + [{"role": "assistant", "content": rf},
             {"role": "user", "content": "List the five lightest entries with their weights, one per line."}]
    x_live, _, t_live = chat(g)
    print(f"G live:     prompt {t_live.get('prompt_n')}, reused {t_live.get('cache_n')}")

    restored = post(f"{ENGINE}/slots/0?action=restore", {"filename": "parity-state.bin"})
    print(f"RESTORE S: {restored['n_restored']} tokens, {restored['timings']['restore_ms']} ms")
    x_back, _, t_back = chat(g)
    print(f"G restored: prompt {t_back.get('prompt_n')}, reused {t_back.get('cache_n')}")

    # The control: two restores of the same file must agree with EACH OTHER if the engine is deterministic.
    # If they do not, the drift is the engine's (adaptive GPU/CPU expert split, threaded float sums), not the
    # restore's, and live-versus-restored cannot be judged by exact text at all.
    post(f"{ENGINE}/slots/0?action=restore", {"filename": "parity-state.bin"})
    x_back2, _, t_back2 = chat(g)
    print(f"G restored again: prompt {t_back2.get('prompt_n')}, reused {t_back2.get('cache_n')}")
    print(json.dumps({"restored_twice_identical": x_back == x_back2,
                      "first_diff_restored_vs_restored": next((i for i, (p, q) in enumerate(zip(x_back, x_back2))
                                                               if p != q), None),
                      "first_diff_live_vs_restored": next((i for i, (p, q) in enumerate(zip(x_live, x_back))
                                                           if p != q), None)}))

    same_tail = (t_live.get("prompt_n"), t_live.get("cache_n")) == (t_back.get("prompt_n"), t_back.get("cache_n"))
    same = x_live == x_back
    print(json.dumps({"same_state_reached": same_tail, "identical_answer": same, "answer_chars": len(x_live)}))
    if not same:
        cut = next((i for i, (p, q) in enumerate(zip(x_live, x_back)) if p != q), min(len(x_live), len(x_back)))
        print(f"first difference at char {cut}")
        print("LIVE:    ", repr(x_live[max(0, cut - 80):cut + 120]))
        print("RESTORED:", repr(x_back[max(0, cut - 80):cut + 120]))
    sys.exit(0 if same and same_tail else 1)


if __name__ == "__main__":
    main()
