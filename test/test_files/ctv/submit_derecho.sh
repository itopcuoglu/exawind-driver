#!/bin/bash
# Submit one Derecho PBS job per CTV sweep run directory (see ctv_sweep.py).
#
# Usage: submit_derecho.sh <kynema_driver binary> <sweep dir> [more sweep dirs...]
#
# Each run directory holding a ctv.yaml gets a single-node job. The driver
# splits the node's ranks into disjoint SGF and UGF groups (--sgf/--ugf).
# Override the defaults below with environment variables, e.g.
#   NRANKS=128 SGF_RANKS=96 UGF_RANKS=32 WALLTIME=01:00:00 ./submit_derecho.sh ...
# DRY_RUN=1 prints the qsub commands without submitting.

set -euo pipefail

ACCOUNT=${ACCOUNT:-wyom0218}
QUEUE=${QUEUE:-main}
PRIORITY=${PRIORITY:-regular}
WALLTIME=${WALLTIME:-01:00:00}
NRANKS=${NRANKS:-128}
SGF_RANKS=${SGF_RANKS:-96}
UGF_RANKS=${UGF_RANKS:-32}

if [[ $# -lt 2 ]]; then
  sed -n '2,12p' "$0"; exit 1
fi
BIN=$(readlink -f "$1"); shift
[[ -x "$BIN" ]] || { echo "not an executable: $BIN" >&2; exit 1; }
(( SGF_RANKS + UGF_RANKS <= NRANKS )) || { echo "SGF_RANKS + UGF_RANKS > NRANKS" >&2; exit 1; }

for root in "$@"; do
  while IFS= read -r yaml; do
    dir=$(dirname "$(readlink -f "$yaml")")
    name=ctv_$(basename "$(dirname "$dir")")_$(basename "$dir")
    cmd=(qsub -A "$ACCOUNT" -q "$QUEUE" -l "job_priority=$PRIORITY"
         -l "select=1:ncpus=128:mpiprocs=$NRANKS" -l "walltime=$WALLTIME"
         -N "${name:0:60}" -j oe -o "$dir/pbs.log" -V
         -- /bin/bash -c "cd '$dir' && mpiexec -n $NRANKS -ppn $NRANKS --cpu-bind core '$BIN' --sgf $SGF_RANKS --ugf $UGF_RANKS ctv.yaml > run.log 2>&1")
    if [[ -n "${DRY_RUN:-}" ]]; then
      printf '%q ' "${cmd[@]}"; echo
    else
      echo "$name: $("${cmd[@]}")"
    fi
  done < <(find "$root" -name ctv.yaml | sort)
done
