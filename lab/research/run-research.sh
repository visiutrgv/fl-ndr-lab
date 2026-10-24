#!/usr/bin/env bash
# One research deployment: three orgs, three hosts each, on separate Docker networks.
#
#   ./run-research.sh <variant> <seed_label> <RUN_ID>
#   example: ./run-research.sh full s1 full-s1
#
# <variant> is full or late. It decides whether each org's backup runs all day
# (full) or only in the test phase (late). The transfer test runs the target org
# late and the peers full, so a full deployment and a late deployment are generated
# from the same profiles and seeds, then combined at analysis time.
#
# Assumes certs already exist (../pilot/gen-certs.sh copied here, see runbook) and
# the client image is built. Starts shared services, launches 9 client runs, waits
# for all of them, then stops the captures.
set -euo pipefail
cd "$(dirname "$0")"

VARIANT=${1:?variant: full or late}
SEED_LABEL=${2:?seed label, e.g. s1}
export RUN_ID=${3:?RUN_ID, e.g. full-s1}
RUNS=${RUNS_DIR:-../../runs}
REPO=$(cd ../.. && pwd)
ORGS=(org-a org-b org-c)
declare -A SUBNET=( [org-a]=172.31.0 [org-b]=172.32.0 [org-c]=172.33.0 )
declare -A NET=( [org-a]=flndr-research_orgneta [org-b]=flndr-research_orgnetb [org-c]=flndr-research_orgnetc )

# 1. Plans: one per host, per org, for this variant and seed. The seed label picks
#    the profile seed so s1/s2/s3 are independent deployments.
declare -A SEEDNUM=( [s1]=1 [s2]=2 [s3]=3 )
for org in "${ORGS[@]}"; do
  prof=profiles/${org}${PROFILE_SUFFIX:-}.yaml
  # Override the profile seed for this deployment seed, keeping it reproducible
  tmp=$(mktemp)
  python3 -c "import yaml,sys; d=yaml.safe_load(open('$prof')); d['seed']=d['seed']*10+${SEEDNUM[$SEED_LABEL]}; yaml.safe_dump(d,open('$tmp','w'))"
  PYTHONPATH="$REPO/src" python3 -m flndr.scenarios plan-org "$tmp" --variant "$VARIANT" \
    --out-root "$RUNS/$RUN_ID/$org"
  rm -f "$tmp"
done

# 2. Web content, shared across all orgs via a fixed content seed, so every org
#    serves identical files from its own path (the web server is multi-homed).
CONTENT_SEED=${SEEDNUM[$SEED_LABEL]}
first_plan=$(ls "$RUNS/$RUN_ID"/org-a/*/plan.yaml | head -1)
mkdir -p "$RUNS/$RUN_ID"/{content,storage}
PYTHONPATH="$REPO/src" python3 -m flndr.scenarios content --plan "$first_plan" \
  --out "$RUNS/$RUN_ID/content" --seed "$CONTENT_SEED"

# 3. Shared services and captures
docker compose up -d storage web capture-a capture-b capture-c
docker compose ps

# 4. One client per host, all concurrent. Each gets its org network, a fixed IP,
#    and the storage/web names pointed at that network's service addresses.
pids=()
for org in "${ORGS[@]}"; do
  sub=${SUBNET[$org]}
  i=0
  # Iterate the host plans that were actually generated, so a profile with two
  # hosts (smoke test) or three (research) both work with no edits here.
  for plan in "$RUNS/$RUN_ID/$org"/*/plan.yaml; do
    out=$(dirname "$plan"); host_id=$(basename "$out")
    i=$((i+1)); ip=${sub}.$((20+i))
    docker run --rm --name "client-${host_id}" \
      --network "${NET[$org]}" --ip "$ip" \
      --env-file ./secrets.env \
      -e FLNDR_ORG_ID="$org" -e FLNDR_HOST_ID="$host_id" -e FLNDR_CLIENT_IP="$ip" \
      --add-host "storage.lab:${sub}.10" --add-host "web.lab:${sub}.11" \
      -v "$PWD/certs/ca.crt:/certs/ca.crt:ro" \
      -v "$REPO/src:/opt/flndr/src:ro" \
      -v "$out:/out" \
      flndr-pilot-client python3 -m flndr.scenarios run "/out/plan.yaml" --out /out &
    pids+=($!)
  done
done

echo "Launched ${#pids[@]} client runs. Waiting..."
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done

# 5. Stop captures cleanly
docker compose stop capture-a capture-b capture-c
docker compose logs --tail 2 capture-a capture-b capture-c | grep -i drop || true
docker compose down

[ "$fail" -eq 0 ] && echo "Deployment $RUN_ID done." || { echo "A client run failed in $RUN_ID"; exit 1; }
