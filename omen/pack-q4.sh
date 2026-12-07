#!/usr/bin/env bash
# Prepare the Qwen4-35B-A3B pack for the main `strata` engine (STRATA_GEOMETRY=q4_lite), following
# docs/QWEN4_35B.md of the tree in engine-q4. Same conventions as the old pack.sh: every step logged under logs/.
set -euo pipefail

ROOT=/opt/strata-omen
TREE=$ROOT/engine-q4
Q4=$ROOT/models-q4
SHARD1=$Q4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
SHARD2=$Q4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
MTP=$Q4/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
TRUNK=$Q4/qwen4-35b-a3b-trunk40.gguf
PROFILE=$ROOT/data-q4/expert-profile.bin

export LD_LIBRARY_PATH=/opt/cuda/lib64
mkdir -p "$ROOT/logs" "$ROOT/pack" "$ROOT/mtp" "$ROOT/data-q4"

# 1. Trunk view: block_count 41 -> 40, merged tensors split (byte-exact slices, no re-quantization).
python3 "$TREE/terminal/tools/qwen4_split_gguf.py" --gguf "$SHARD1" --out "$TRUNK" 2>&1 | tee "$ROOT/logs/q4-split.log"

# 2. The pack the engine reads with --pack (dense tensors + expert index; the PLE table stays in shard 2).
python3 "$TREE/terminal/tools/iq_pack.py" --gguf "$TRUNK" --out "$ROOT/pack" --compat-bf16 2>&1 | tee "$ROOT/logs/q4-pack.log"

# 3. The expert-cache ranking: uniform 40 x 256, the pack's own table.
python3 "$TREE/terminal/tools/make_profile.py" --no-base --n-layer 40 --n-expert 256 --out "$PROFILE" 2>&1 | tee "$ROOT/logs/q4-profile.log"

# 4. The published MTP sidecar as the engine's drafter runtime (core/mtp.cpp speaks Flash-Next's fc_* layout).
python3 "$TREE/terminal/tools/mtp_qwen4_rt.py" --gguf "$MTP" --out "$ROOT/mtp/rt" 2>&1 | tee "$ROOT/logs/q4-mtp-rt.log"

echo "pack-q4: done"
ls -la "$ROOT/pack" "$ROOT/mtp/rt" "$PROFILE" | tee -a "$ROOT/logs/q4-pack.log"
