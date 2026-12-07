"""Switch omen's engine into, or back out of, the deterministic mode the engine's docs prescribe for exact
comparisons (docs/BATCHING.md: `--pcie-frac 0 --adapt-every 1000000`, STRATA_IQ_MT_MIN=1).

Why: in production the adaptive tier moves experts between GPU and CPU between requests and the CPU sums
in threads, so the same state answered twice at temperature 0 drifted apart (two restores of ONE file
differed at character 163). Exact text can only judge a restore when that drift is frozen.

  omen-exact-mode.py on     back up strata.json, add the flags
  omen-exact-mode.py off    put the backup back
"""
import json
import pathlib
import shutil
import sys

cfg_path = pathlib.Path("/opt/strata-omen/strata.json")
backup = cfg_path.with_name("strata.json.before-exact-mode")

if sys.argv[1] == "on":
    shutil.copy2(cfg_path, backup)
    cfg = json.loads(cfg_path.read_text())
    cfg["args"] += ["--pcie-frac", "0", "--adapt-every", "1000000"]
    cfg.setdefault("env", {})["STRATA_IQ_MT_MIN"] = "1"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    print("exact mode on")
else:
    shutil.move(backup, cfg_path)
    print("exact mode off: production config restored")
