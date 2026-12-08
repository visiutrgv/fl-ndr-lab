#!/usr/bin/env bash
# Run the six research deployments back to back, unattended, and Zeek + report each.
#
#   ./run-all.sh                 # all six, skipping any already done
#   ./run-all.sh "full s1 full-s1" "late s1 late-s1"   # only these
#
# Resumable: a deployment whose report/results.csv exists is skipped, so if the run
# is interrupted (reboot, disk, a crash), just run it again and it continues.
# A failed report goes to report.failed.txt and is never counted as done.
# A deployment folder left behind by an interrupted attempt is moved aside to
# <run_id>.aborted-<time> before a fresh start, so attempts never append to one
# manifest (the cause of the full-s2 duplicate session ids).
#
# Env:
#   PCAP=keep|gzip|delete   what to do with pcaps after Zeek (default keep)
#   MIN_FREE_GB=25          stop before a run if the disk has less free than this
#   KEEP_PCAP=1             alias for PCAP=keep (back compat)
#   PUBLISH=1               after each graded deployment, regenerate the pooled
#                           tables and git push them (publish.sh; PUBLISH_BRANCH
#                           picks the branch, default milestone2)
#
# Not set -e: one failed deployment is logged and the rest still run.
set -uo pipefail
cd "$(dirname "$0")"
REPO=$(cd ../.. && pwd)
RUNS=${RUNS_DIR:-$REPO/runs}
PCAP=${PCAP:-keep}
MIN_FREE_GB=${MIN_FREE_GB:-25}
PUBLISH=${PUBLISH:-0}

# After each graded deployment, pool all results and push them (see publish.sh).
publish() {
  ./publish.sh >> "$RUNS/$1/run.log" 2>&1 \
    && echo "=== $(date '+%F %T') published results after $1 ===" \
    || echo "publish failed after $1 (see run.log); the run continues" >&2
}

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

  if [ -f "$RUNS/$run_id/report/results.csv" ]; then
    echo "=== $run_id already done, skipping ==="
    summary+=("$run_id skipped (done)")
    continue
  fi

  # Traffic finished but the report failed: never rerun traffic on top of it.
  # Fix the cause, then grade it by hand (python -m flndr.research runs/$run_id).
  if [ -f "$RUNS/$run_id/report.failed.txt" ] || [ -f "$RUNS/$run_id/report.txt" ]; then
    echo "=== $run_id has traffic but no results.csv; grade it by hand, skipping ===" >&2
    summary+=("$run_id SKIPPED report failed earlier (see report.failed.txt or report.txt)")
    continue
  fi

  # Leftovers from an interrupted attempt: move aside so manifests start empty
  if [ -d "$RUNS/$run_id" ] && [ -n "$(ls -A "$RUNS/$run_id" 2>/dev/null)" ]; then
    aside="$RUNS/$run_id.aborted-$(date +%Y%m%d-%H%M%S)"
    mv "$RUNS/$run_id" "$aside"
    echo "=== moved partial $run_id to $aside ==="
  fi

  # Disk guard: a full deployment writes large pcaps; stop rather than fill the disk
  free_gb=$(df -BG --output=avail "$RUNS" 2>/dev/null | tail -1 | tr -dc '0-9')
  if [ -n "$free_gb" ] && [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
    echo "LOW DISK: ${free_gb}G free, need ${MIN_FREE_GB}G. Stopping before $run_id." >&2
    summary+=("$run_id SKIPPED low-disk-${free_gb}G")
    break
  fi

  # Containers left by an interrupted start keep capturing into the old folder even
  # after it is moved aside, and compose reuses them (late-s2, 2026-11-29). Remove
  # every lab container before each start so captures always belong to this run.
  docker ps -q --filter name=client- | xargs -r docker stop >/dev/null 2>&1
  RUN_ID="$run_id" docker compose down --remove-orphans >/dev/null 2>&1
  if [ -n "$(docker ps -q --filter label=com.docker.compose.project=flndr-research)" ]; then
    echo "lab containers still running after cleanup; not starting $run_id" >&2
    summary+=("$run_id SKIPPED leftover lab containers")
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

    # Report (needs the venv and torch for the research config).
    # Only a successful report is named report.txt; a failure is report.failed.txt.
    if ( cd "$REPO" && . .venv/bin/activate && \
         python -m flndr.research "runs/$run_id" --config configs/research.yaml ) \
         > "$RUNS/$run_id/report.tmp" 2>&1; then
      mv "$RUNS/$run_id/report.tmp" "$RUNS/$run_id/report.txt"
      report_ok=1
    else
      mv "$RUNS/$run_id/report.tmp" "$RUNS/$run_id/report.failed.txt"
      report_ok=0
    fi

    # Capture housekeeping
    case "${KEEP_PCAP:+keep}${PCAP}" in
      *delete) rm -f "$RUNS/$run_id"/*/captures/*.pcap ;;
      *gzip)   gzip -f "$RUNS/$run_id"/*/captures/*.pcap ;;
      *)       : ;;  # keep
    esac

    if [ "$report_ok" = 1 ]; then
      summary+=("$run_id OK")
      echo "=== $(date '+%F %T') finished $run_id ==="
      [ "$PUBLISH" = 1 ] && publish "$run_id"
    else
      summary+=("$run_id REPORT FAILED (see $RUNS/$run_id/report.failed.txt)")
      echo "=== $(date '+%F %T') report FAILED for $run_id ===" >&2
    fi
  else
    summary+=("$run_id FAILED (see $RUNS/$run_id/run.log)")
    echo "=== $(date '+%F %T') FAILED $run_id ===" >&2
  fi
done

printf '\n==== summary ====\n'
printf '  %s\n' "${summary[@]}"
