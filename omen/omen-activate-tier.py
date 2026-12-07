"""Activate the disk tier on omen: the patched server and the config, each with a backup beside it."""
import json
import pathlib
import shutil
import time

stamp = time.strftime("%Y%m%d-%H%M%S")
engine = pathlib.Path("/opt/strata-omen/engine/serve")
server, staged = engine / "server.py", engine / "server.py.next"
shutil.copy2(server, engine / f"server.py.before-tier-{stamp}")
shutil.move(staged, server)

cfg_path = pathlib.Path("/opt/strata-omen/strata.json")
shutil.copy2(cfg_path, cfg_path.with_name(f"strata.json.before-tier-{stamp}"))
cfg = json.loads(cfg_path.read_text())
cfg["disk_tier"] = {"min_tokens": 16384, "resave_growth": 16384, "max_gib": 64}
cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
print("activated:", cfg["slot_save_path"], cfg["disk_tier"])
