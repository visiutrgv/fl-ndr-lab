#!/usr/bin/env bash
# Protocol model seeds: regrade deployments and transfer combinations with
# classifier seeds 1 and 2 (seed 0 is the configured one, already in report/).
# Analysis only: reads captures and manifests already on disk, writes report-m<N>/.
#
#   ./model-seeds.sh --runs "full-s1 full-s2 full-s3 late-s1 late-s2" --transfer "s1 s2"
#   ./model-seeds.sh --runs "late-s3" --transfer "s3"          # on the VM that holds late-s3
#
# Resumable: any report-m<N>/results.csv that exists is skipped. Each deployment is
# graded before its transfer combinations, because flndr.transfer checks the target's
# local row against late-<seed>/report-m<N>/. Stops on the first failure.
set -euo pipefail
cd "$(dirname "$0")/../.."
. .venv/bin/activate

RUNS_LIST=""; TRANSFER_LIST=""; MODEL_SEEDS="1 2"
while [ $# -gt 0 ]; do
  case "$1" in
    --runs) RUNS_LIST=$2; shift 2 ;;
    --transfer) TRANSFER_LIST=$2; shift 2 ;;
    --model-seeds) MODEL_SEEDS=$2; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done

for m in $MODEL_SEEDS; do
  for r in $RUNS_LIST; do
    if [ -f "runs/$r/report-m$m/results.csv" ]; then
      echo "=== $r model seed $m already graded, skipping ==="; continue
    fi
    echo "=== $(date '+%F %T') grading $r model seed $m ==="
    python -m flndr.research "runs/$r" --config configs/research.yaml --model-seed "$m" \
      > "runs/$r/report-m$m.txt" 2>&1 || { echo "FAILED: see runs/$r/report-m$m.txt" >&2; exit 1; }
  done
  for s in $TRANSFER_LIST; do
    todo=0
    for t in a b c; do [ -f "runs/transfer-$t-$s/report-m$m/results.csv" ] || todo=1; done
    if [ "$todo" = 0 ]; then
      echo "=== transfer $s model seed $m already done, skipping ==="; continue
    fi
    echo "=== $(date '+%F %T') transfer $s model seed $m ==="
    if ! python -m flndr.transfer runs --seeds "$s" --config configs/research.yaml --model-seed "$m" \
         | tee "runs/transfer-$s-m$m.txt"; then
      echo "FAILED: local check or error, see runs/transfer-$s-m$m.txt" >&2; exit 1
    fi
  done
done
echo "=== $(date '+%F %T') model seeds done ==="
