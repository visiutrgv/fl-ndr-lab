#!/usr/bin/env bash
# Run the six research deployments back to back, unattended, and Zeek + report each.
#
#   ./run-all.sh                 # all six, skipping any already done
#   ./run-all.sh "full s1 full-s1" "late s1 late-s1"   # only these
#
# Resumable: a deployment whose report.txt already exists is skipped, so if the run
# is interrupted (reboot, disk, a crash), just run it again and it continues.
#
# Env:
#   PCAP=keep|gzip|delete   what to do with pcaps after Zeek (default keep)
#   MIN_FREE_GB=25          stop before a run if the disk has less free than this
#   KEEP_PCAP=1             alias for PCAP=keep (back compat)
#
# Not set -e: one failed deployment is logged and the rest still run.
set -uo pipefail
cd "$(dirname "$0")"
REPO=$(cd ../.. && pwd)
RUNS=${RUNS_DIR:-$REPO/runs}
PCAP=${PCAP:-keep}
MIN_FREE_GB=${MIN_FREE_GB:-25}

# Default plan: full and late, three seeds each. Override by passing args.
if [ "$#" -gt 0 ]; then
  DEPLOYMENTS=("$@")
else
  DEPLOYMENTS=(
    "full s1 full-s1" "full s2 full-s2" "full s3 full-s3"
    "late s1 late-s1" "late s2 late-s2" "late s3 late-s3"
  )
fi

summary=()
for d in "${DEPLOYMENTS[@]}"; do
  # shellcheck disable=SC2086
  set -- $d; variant=$1 seed=$2 run_id=$3

  if [ -f "$RUNS/$run_id/report.txt" ]; then
    echo "=== $run_id already done, skipping ==="
    summary+=("$run_id skipped (done)")
    continue
  fi

  # Disk guard: a full deployment writes large pcaps; stop rather than fill the disk
  free_gb=$(df -BG --output=avail "$RUNS" 2>/dev/null | tail -1 | tr -dc '0-9')
  if [ -n "$free_gb" ] && [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
    echo "LOW DISK: ${free_gb}G free, need ${MIN_FREE_GB}G. Stopping before $run_id." >&2
    summary+=("$run_id SKIPPED low-disk-${free_gb}G")
    break
  fi

  echo "=== $(date '+%F %T') starting $run_id (${free_gb:-?}G free) ==="
  mkdir -p "$RUNS/$run_id"

  if ./run-research.sh "$variant" "$seed" "$run_id" > "$RUNS/$run_id/run.log" 2>&1; then
    # Zeek per org, run as the current user so no sudo is needed unattended
    for org in org-a org-b org-c; do
      mkdir -p "$RUNS/$run_id/$org/zeek"
      docker run --rm --user "$(id -u):$(id -g)" \
        -v "$RUNS/$run_id/$org":/data -w /data/zeek zeek/zeek:lts \
        zeek -C -r "/data/captures/$org.pcap" LogAscii::use_json=T \
        >> "$RUNS/$run_id/run.log" 2>&1
    done

    # Report (needs the venv and torch for the research config)
    ( cd "$REPO" && . .venv/bin/activate && \
      python -m flndr.research "runs/$run_id" --config configs/research.yaml ) \
      > "$RUNS/$run_id/report.txt" 2>&1

    # Capture housekeeping
    case "${KEEP_PCAP:+keep}${PCAP}" in
      *delete) rm -f "$RUNS/$run_id"/*/captures/*.pcap ;;
      *gzip)   gzip -f "$RUNS/$run_id"/*/captures/*.pcap ;;
      *)       : ;;  # keep
    esac

    summary+=("$run_id OK")
    echo "=== $(date '+%F %T') finished $run_id ==="
  else
    summary+=("$run_id FAILED (see $RUNS/$run_id/run.log)")
    echo "=== $(date '+%F %T') FAILED $run_id ===" >&2
  fi
done

printf '\n==== summary ====\n'
printf '  %s\n' "${summary[@]}"
