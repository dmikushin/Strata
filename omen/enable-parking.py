"""Enable conversation parking on omen's Strata engine.

Why: with --prompt-cache 1 and parking off (budget 0, the engine's default) the engine keeps ONE live
conversation. dario's main session and its sub-agents alternate, so every request found the other
conversation's state and read its whole history again: /metrics showed 4 of 500 requests reused,
0.66M of 88.7M prompt tokens (0.7%). The engine's own docs (DETAILS.md "Multiple conversations")
name --conversation-cache-mib as the cure for exactly that alternation.

The budget here is a first value for MEASURING snapshot size, not a sized one: the engine refuses to
park below its 2560 MiB RAM floor, so an oversized budget cannot push the host into swap.
"""
import json
import pathlib
import shutil
import time

path = pathlib.Path("/opt/strata-omen/strata.json")
backup = path.with_name(f"strata.json.before-parking-{time.strftime('%Y%m%d-%H%M%S')}")
shutil.copy2(path, backup)

cfg = json.loads(path.read_text())
args = cfg["args"]


def set_flag(name, value):
    if name in args:
        args[args.index(name) + 1] = value
    else:
        args.extend([name, value])


set_flag("--prompt-cache", "6")                  # the engine's default; 1 was this deployment's choice
set_flag("--conversation-cache-mib", "6144")
set_flag("--conversation-cache-slots", "4")
path.write_text(json.dumps(cfg, indent=2) + "\n")

print("backup:", backup)
print("args now:", " ".join(a for a in args if a.startswith("--prompt-cache") or a.startswith("--conversation")),
      [args[args.index(f) + 1] for f in ("--prompt-cache", "--conversation-cache-mib", "--conversation-cache-slots")])
