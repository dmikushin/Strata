#!/usr/bin/env bash
# Attach gdb to a glimmer_runner that stopped itself for the debugger (GLIMMER_GDB_ON_FAIL=1).
#
# The runner sends itself SIGSTOP inside gdb_wait() after printing the failing check, so the
# process sits in state T with its live call stack. gdb runs as root: this host has
# kernel.yama.ptrace_scope=1 (only an ancestor may ptrace), and we are not the runner's parent.
# After the backtrace is saved the process is resumed with SIGCONT, so the failure path ends as
# it would have without the mode and the router reloads the model.
#
# Usage: glimmer-gdb-attach.sh [--keep-stopped]
#   OUT=<file>   where the report goes (default ~/scratch/strata/glimmer-crash-gdb.log)
# Exit codes: 0 attached, 3 no stopped runner.
set -uo pipefail

OUT=${OUT:-/home/marcusmae/scratch/strata/glimmer-crash-gdb.log}
KEEP_STOPPED=0
[[ ${1:-} == "--keep-stopped" ]] && KEEP_STOPPED=1

pid=""
for d in /proc/[0-9]*; do
    [[ -r "$d/comm" ]] || continue
    [[ "$(cat "$d/comm" 2>/dev/null)" == "glimmer_runner" ]] || continue
    state=$(awk '{print $3}' "$d/stat" 2>/dev/null)
    if [[ "$state" == "T" ]]; then pid=${d#/proc/}; break; fi
done

if [[ -z "$pid" ]]; then
    echo "glimmer-gdb-attach: no stopped glimmer_runner" >&2
    exit 3
fi

{
    echo "=== $(date -Is) stopped glimmer_runner pid $pid"
    echo "--- cmdline:"; tr '\0' ' ' < "/proc/$pid/cmdline"; echo
    echo "--- env (GLIMMER_/OMP_):"; tr '\0' '\n' < "/proc/$pid/environ" | grep -E '^(GLIMMER_|OMP_)' || true
    echo "--- gdb:"
} | tee "$OUT"

sudo -n gdb -q -batch -p "$pid" \
    -ex 'set pagination off' \
    -ex 'info threads' \
    -ex 'thread apply all bt' \
    2>&1 | tee -a "$OUT"

if [[ $KEEP_STOPPED -eq 0 ]]; then
    sudo -n kill -CONT "$pid" && echo "=== $(date -Is) resumed pid $pid (SIGCONT)" | tee -a "$OUT"
fi
