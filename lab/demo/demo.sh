#!/usr/bin/env bash
# demo.sh: live class demo for FL-NDR (Benign-Behavior Transfer)
#
# Reruns one peer-observed combination: target Company B, deployment seed s1,
# classifier seed 1. Shows false alarms and attacks caught for the three ways to
# learn, then proves the rerun matches the original result.
#
# Usage (from anywhere on VM 102):
#   bash ~/fl-ndr-lab/demo.sh             # live demo, pauses between steps
#   bash ~/fl-ndr-lab/demo.sh --rehearse  # same, no pauses, saves output for backup
#   bash ~/fl-ndr-lab/demo.sh --replay    # no compute: shows the saved rehearsal output
#
# The real results are backed up first and restored if the rerun differs in any way,
# so running this never changes the study's results.

set -u
REPO=~/fl-ndr-lab
TARGET=org-b
SEED=s1
MSEED=1
RESULT_DIR="runs/transfer-b-$SEED/report-m$MSEED"
BACKUP=~/demo-backup-report-m$MSEED
SAVED=~/demo-output.txt
MODE=${1:-live}

B=$'\e[1m'; Y=$'\e[1;33m'; G=$'\e[1;32m'; R=$'\e[1;31m'; C=$'\e[1;36m'; N=$'\e[0m'

pause() { [ "$MODE" = "live" ] && read -r -p "${C}[press Enter]${N} " _; echo; }
say()   { echo; echo "${Y}== $* ==${N}"; echo; }

cd "$REPO" || { echo "${R}Cannot find $REPO${N}"; exit 1; }
# shellcheck disable=SC1091
source .venv/bin/activate || { echo "${R}No .venv in $REPO${N}"; exit 1; }

# ---- verbose runner: real progress from the actual code (display only) ----
write_runner() {
cat > /tmp/flndr_demo_run.py <<'PY'
"""Runs flndr.transfer exactly as the study did, but prints each real step as it happens.
Hooks only print; they pass every argument and return value through unchanged."""
import sys, time, threading
import flndr.experiment as E
import flndr.transfer as T

T0 = time.time()
last = [time.time()]
B, D, G, Y, N = "\033[1m", "\033[2m", "\033[1;32m", "\033[1;33m", "\033[0m"
NAMES = {"local": "Alone", "fedavg": "Shared model", "fedrep": "Shared + personal part"}
COMPANY = lambda o: "Company " + o.replace("org-", "").upper()
TARGET = sys.argv[sys.argv.index("--targets") + 1]

def say(msg, indent=0):
    t = int(time.time() - T0)
    print(f"{D}[{t // 60:02d}:{t % 60:02d}]{N} " + "  " * indent + msg, flush=True)
    last[0] = time.time()

def heartbeat():
    while True:
        time.sleep(2)
        if time.time() - last[0] >= 8:
            say(f"{D}... still working{N}", 2)
threading.Thread(target=heartbeat, daemon=True).start()

def hook(mod, name, before=None, after=None):
    f = getattr(mod, name)
    def w(*a, **k):
        if before: before(*a, **k)
        r = f(*a, **k)
        if after: after(r, *a, **k)
        return r
    setattr(mod, name, w)

# 1. Loading each company's lab run
def _load_before(run_dir, org):
    role = "the TARGET: never saw the backup" if org == TARGET else "a PEER: already knows the backup"
    say(f"{B}Loading {COMPANY(org)}{N} from lab run {run_dir.name}  ({role})")
hook(T, "load_org", _load_before)

# 2. Preparing each company's data
order = []
def _prep_before(o, cfg):
    order.append(o.org_id)
    say(f"{B}{COMPANY(o.org_id)}{N}: checking every session against the server's file receipts and Zeek")
def _prep_after(st, o, cfg):
    w = st.windows
    lab = w["label"].value_counts()
    say(f"cut traffic into {len(w):,} five-minute windows "
        f"({lab.get('benign', 0):,} normal, {lab.get('malicious', 0):,} attack)", 1)
    say(f"proven attacks (files reached the attacker's server): {len(st.episodes)}", 1)
    say(f"anomaly filter passes {int(st.candidate.sum()):,} windows to the classifier; "
        f"{st.reports['train_rows']:,} rows for training", 1)
hook(E, "prepare_org", _prep_before, _prep_after)
hook(E, "check_no_leakage", None, lambda r, *a, **k: say(f"{G}no session appears in two phases (no leakage){N}", 1))

# 3. Training the three ways
cur = {"m": None, "i": 0}
for m, f in list(E.METHODS.items()):
    def make(m=m, f=f):
        def w(*a, **k):
            cur["m"], cur["i"] = m, 0
            what = {"local": "each company trains only on its own traffic",
                    "fedavg": "the three companies average one shared model",
                    "fedrep": "they share most of the model; each keeps its own last layer"}[m]
            say(f"{Y}Training: {NAMES[m]}{N}  ({what})")
            r = f(*a, **k)
            say("training done", 1)
            return r
        return w
    E.METHODS[m] = make()

# 4. Grading on the test period
def _grade_after(g, *a, **k):
    org = order[cur["i"]] if cur["i"] < len(order) else "?"
    cur["i"] += 1
    mark = f"{B}<- target{N}" if org == TARGET else ""
    say(f"graded {COMPANY(org)} with {NAMES[cur['m']]}: "
        f"{g.get('false_alerts')} false alarms, caught {g.get('episodes_detected')} of {g.get('episodes')} attacks {mark}", 1)
hook(E, "grade", None, _grade_after)

say(f"{B}Start: target {COMPANY(TARGET)}, peers know the backup, the target does not{N}")
rc = T.main(sys.argv[1:])
say(f"{G}Finished{N}")
sys.exit(rc)
PY
}
run_transfer() {
  write_runner
  PYTHONUNBUFFERED=1 python /tmp/flndr_demo_run.py runs --seeds "$SEED" --targets "$TARGET" \
      --model-seed "$MSEED" --config configs/research.yaml
}

summary() {
  # Plain-language table from the result file: false alarms and attacks caught.
  python - "$RESULT_DIR/results.csv" "$TARGET" <<'PY'
import sys, pandas as pd
df = pd.read_csv(sys.argv[1]); df = df[df.org_id == sys.argv[2]].set_index("method")
names = {"local": "Alone", "fedavg": "Shared model", "fedrep": "Shared + personal part"}
print(f"{'':26}{'False alarms':>14}{'Attacks caught':>18}")
for m in ["local", "fedavg", "fedrep"]:
    r = df.loc[m]
    print(f"{names[m]:26}{int(r.false_alerts):>14}{int(r.episodes_detected):>12} of {int(r.episodes)}")
PY
}

if [ "$MODE" = "--replay" ]; then
  say "Saved demo output (replay)"
  [ -f "$SAVED" ] && cat "$SAVED" || echo "${R}No saved output at $SAVED. Run --rehearse first.${N}"
  say "Company B, in plain numbers"
  summary
  exit 0
fi

clear
say "FL-NDR live demo: does sharing 'normal' help a company that has never seen a new service?"
echo "Target: ${B}Company B${N}. B has never seen the new backup service."
echo "Its two peers, A and C, have. We train three ways and grade against attacks we proved happened:"
echo "  1. ${B}Alone${N}                   B trains only on its own traffic"
echo "  2. ${B}Shared model${N}            all three companies average one model (FedAvg)"
echo "  3. ${B}Shared + personal part${N}  share most of the model, B keeps its own last layer (FedRep)"
pause

# Back up the real result so the study is never changed by the demo.
rm -rf "$BACKUP"; cp -r "$RESULT_DIR" "$BACKUP"

say "Training and grading, step by step (about 3 minutes)"
START=$(date +%s)
if [ "$MODE" = "--rehearse" ]; then
  run_transfer | tee "$SAVED"; RC=${PIPESTATUS[0]}
else
  run_transfer; RC=$?
fi
echo "(took $(( $(date +%s) - START )) seconds)"

if [ "$RC" -ne 0 ]; then
  echo "${R}The live run failed. Restoring the real result and showing the saved run instead.${N}"
  rm -rf "$RESULT_DIR"; cp -r "$BACKUP" "$RESULT_DIR"
  [ -f "$SAVED" ] && cat "$SAVED"
fi
pause

say "Company B, in plain numbers"
summary
echo
echo "${B}Zero false alarms looks perfect. But it stopped catching attacks it used to catch.${N}"
echo "${B}It didn't get smarter. It went quiet.${N}"
pause

say "Can you trust it? The rerun must match the original result exactly"
if diff -q "$BACKUP/results.csv" "$RESULT_DIR/results.csv" >/dev/null; then
  echo "${G}identical: same data, same settings, same answer${N}"
else
  echo "${R}differs from the original; restoring the original result${N}"
  rm -rf "$RESULT_DIR"; cp -r "$BACKUP" "$RESULT_DIR"
fi
echo
say "Done"
