#!/bin/bash
# Submit one Derecho PBS job per CTV sweep run directory (see ctv_sweep.py).
#
# Usage: submit_derecho.sh <binary> <sweep dir> [more sweep dirs...]
#
# Each run directory gets a single-node job. A directory with a ctv.yaml is a
# coupled run: <binary> is kynema_driver, which splits the node's ranks into
# disjoint SGF and UGF groups (--sgf/--ugf). A directory with only ctv-sgf.inp
# is a standalone SGF run (ctv_sweep.py setup --standalone): <binary> is
# kynema_sgf, run on SGF_RANKS ranks.
# Override the defaults below with environment variables, e.g.
#   NRANKS=128 SGF_RANKS=96 UGF_RANKS=32 WALLTIME=01:00:00 ./submit_derecho.sh ...
# NGPUS=4 asks for a GPU node (4 A100s) instead: NRANKS ranks (at most one
# per GPU), each bound to its own GPU through NCAR's set_gpu_rank.
# DRY_RUN=1 prints the qsub commands without submitting.

set -euo pipefail

ACCOUNT=${ACCOUNT:-wyom0218}
QUEUE=${QUEUE:-main}
PRIORITY=${PRIORITY:-regular}
WALLTIME=${WALLTIME:-01:00:00}
NRANKS=${NRANKS:-128}
SGF_RANKS=${SGF_RANKS:-96}
UGF_RANKS=${UGF_RANKS:-32}
NGPUS=${NGPUS:-0}
# Input file names, for other cases (e.g. the cylinder: cylinder.yaml and
# cylinder-sgf.inp) and the job-name prefix
DRIVER_INPUT=${DRIVER_INPUT:-ctv.yaml}
SGF_INPUT=${SGF_INPUT:-ctv-sgf.inp}
NAME_PREFIX=${NAME_PREFIX:-ctv}

if [[ $# -lt 2 ]]; then
  sed -n '2,15p' "$0"; exit 1
fi
BIN=$(readlink -f "$1"); shift
[[ -x "$BIN" ]] || { echo "not an executable: $BIN" >&2; exit 1; }
if (( NGPUS > 0 )); then
  (( NRANKS <= NGPUS )) || { echo "NRANKS > NGPUS: one rank per GPU" >&2; exit 1; }
  SELECT="select=1:ncpus=64:ngpus=$NGPUS:mpiprocs=$NRANKS"
  LAUNCH="--cpu-bind none set_gpu_rank"
else
  SELECT="select=1:ncpus=128:mpiprocs=$NRANKS"
  LAUNCH="--cpu-bind core"
fi
(( SGF_RANKS + UGF_RANKS <= NRANKS )) || { echo "SGF_RANKS + UGF_RANKS > NRANKS" >&2; exit 1; }

for root in "$@"; do
  while IFS= read -r inp; do
    dir=$(dirname "$(readlink -f "$inp")")
    name=${NAME_PREFIX}_$(basename "$(dirname "$dir")")_$(basename "$dir")
    if [[ -f "$dir/$DRIVER_INPUT" ]]; then
      run="mpiexec -n $NRANKS -ppn $NRANKS $LAUNCH '$BIN' --sgf $SGF_RANKS --ugf $UGF_RANKS $DRIVER_INPUT"
    else
      run="mpiexec -n $SGF_RANKS -ppn $SGF_RANKS $LAUNCH '$BIN' $SGF_INPUT"
    fi
    cmd=(qsub -A "$ACCOUNT" -q "$QUEUE" -l "job_priority=$PRIORITY"
         -l "$SELECT" -l "walltime=$WALLTIME"
         -N "${name:0:60}" -j oe -o "$dir/pbs.log" -V
         -- /bin/bash -c "cd '$dir' && $run > run.log 2>&1")
    if [[ -n "${DRY_RUN:-}" ]]; then
      printf '%q ' "${cmd[@]}"; echo
    else
      echo "$name: $("${cmd[@]}")"
    fi
  done < <(find "$root" -name "$SGF_INPUT" | sort)
done
