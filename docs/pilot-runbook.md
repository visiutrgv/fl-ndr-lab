# Milestone 1 pilot runbook

Goal: one organization, one legitimate backup workflow, one emulated exfiltration workflow, verified labels, Zeek features, and a local classifier graded on unseen sessions.

Everything here runs inside **one VM**. All lab traffic stays on a Docker bridge inside that VM, so no new Proxmox networking is needed for the pilot and nothing touches the range networks.

## 0. The VM

| Setting | Value | Why |
|---|---|---|
| OS | Debian 13 | Same base as the rest of the range |
| CPU / RAM | 4 vCPU, 8 GB | Pilot traffic is light. Measure, then size the 3 org lab |
| Disk | 100 GB on `ssd-thin` | Captures and Zeek writes are heavy; keep them off the spindle |
| Network | Admin LAN only | Needed for `git` and image pulls. The compose stack publishes no ports |

- The stack has no `ports:` entries, so nothing in it is reachable from the LAN. Lab services only listen on the internal `br-lab` bridge.
- Take a snapshot after setup and delete it after the pilot (`host-hardware-and-storage.md` rule on forgotten snapshots).

## 1. Install Docker and get the code

Install Docker Engine and the Compose plugin from Docker's Debian instructions (docs.docker.com/engine/install/debian), then:

```bash
sudo apt install -y python3-venv python3-yaml git
git clone https://github.com/visiutrgv/fl-ndr-lab.git
cd fl-ndr-lab
export REPO=$PWD
```

- `python3-yaml` lets the planner run on the VM itself without a virtualenv.
- `REPO` is used below so every command works from any folder.

## 2. Certificates and accounts (once per lab build)

```bash
cd $REPO/lab/pilot
./gen-certs.sh
```

- Creates a lab CA, a TLS certificate for `storage.lab` and one for `web.lab`, signed by that CA.
- Creates two WebDAV accounts on the same server: `backup` (legitimate) and `drop` (attacker controlled). Same server and same client software for both labels, so the model can't learn "this program means malicious".
- Writes the client passwords to `secrets.env` (gitignored, mode 600).
- Renames the CA key to `certs/ca.key.REMOVE-ME`. Move it to Bitwarden, then delete it from the VM. The lab only needs the CA certificate.

## 3. Plan the run

```bash
export RUN_ID=pilot-001
mkdir -p $REPO/runs/$RUN_ID/{captures,storage,content,client,zeek}
cd $REPO
PYTHONPATH=src python3 -m flndr.scenarios plan lab/pilot/profiles/pilot-a.yaml --out runs/$RUN_ID/client/plan.yaml
PYTHONPATH=src python3 -m flndr.scenarios content --plan runs/$RUN_ID/client/plan.yaml --out runs/$RUN_ID/content
```

- `RUN_ID` names the run folder. Compose refuses to start without it, so two runs can never write into the same folders.
- `mkdir -p` creates the bind mount folders first. Compose's long bind syntax fails if the source folder is missing instead of silently creating a root owned one.
- `plan` expands the profile and its seed into a concrete schedule. Read `plan.yaml` before running: it is the reviewable record of what the run will do.
- `content` writes the files the web service serves for background downloads.

## 4. Run the scenario (about 2 hours)

Use `tmux` so the run survives an SSH disconnect.

```bash
cd $REPO/lab/pilot
docker compose build
docker compose up -d storage web capture
docker compose ps
docker compose run --rm client python3 -m flndr.scenarios run /out/plan.yaml --out /out
docker compose stop capture
docker compose down
```

- `build` builds the client image (same rclone binary as the server, plus Python and curl) and the small tcpdump image.
- `up -d storage web capture` starts the WebDAV server, the content server and the capture in the background. `ps` should show all three running before you continue. If `capture` exited, run `docker compose logs capture`: usually `br-lab` did not exist yet, so run `up -d` again.
- `run --rm client ...` starts the client once, in the foreground, and removes the container afterwards. The runner sleeps until each session's planned time, runs it, and appends one line to `runs/$RUN_ID/client/manifest.jsonl`.
- `stop capture` sends SIGTERM. tcpdump flushes and closes the pcap cleanly. Stop it **after** the client finishes, or the last sessions have no packets and the verifier marks them `no_traffic`.
- Check for capture drops before `down`: `docker compose logs capture | tail -n 3`. tcpdump prints `packets dropped by kernel` on exit; it should be `0`. pilot-001 (before the `-B` buffer was added) dropped enough to leave 0.4 MB of gaps in two exfiltration sessions.
- Record the image digests for the run notes:

```bash
docker image inspect --format '{{index .RepoDigests 0}}' rclone/rclone:1.70.3
```

## 5. Zeek over the capture

```bash
cd $REPO/runs/$RUN_ID
docker run --rm -v "$PWD":/data -w /data/zeek zeek/zeek:lts \
  zeek -C -r /data/captures/pilot.pcap LogAscii::use_json=T
ls zeek/
```

- `-v "$PWD":/data` mounts the run folder into the container. `-w /data/zeek` makes Zeek write its logs into `runs/$RUN_ID/zeek/`.
- `-r` reads the pcap offline. `-C` ignores checksum errors: virtual NICs offload checksums, so captured packets often look corrupt and Zeek would otherwise skip them.
- `LogAscii::use_json=T` writes JSON lines, which `flndr.zeek` reads.
- If `zeek` is not on the image's PATH, call `/usr/local/zeek/bin/zeek`.
- Pin the Zeek image digest the same way as rclone once the first run works.

Quick sanity checks before the full report:

```bash
grep -c '"id.resp_h":"172.30.0.10"' zeek/conn.log
python3 -c "import json;r=[json.loads(l) for l in open('zeek/conn.log')];print(sum(x.get('missed_bytes',0) for x in r))"
```

- The first count should be well above the number of transfer sessions (rclone opens several connections per session).
- The second number should be `0`. Anything else means the capture dropped packets.

## 6. The Milestone 1 report

```bash
cd $REPO
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest
python -m flndr.pilot runs/$RUN_ID --config configs/pilot.yaml
```

- `pip install -e '.[dev]'` installs this package in editable mode plus pytest. Add `[torch]` when switching `model: torch` in the config.
- `pytest` runs the leakage, verifier, threshold and federation tests. Run it before trusting any report.
- `flndr.pilot` writes `runs/$RUN_ID/report/`: the session ledger, every window with its label and phase, results, and `trace.md`.

## 7. Milestone 1 is done when

- [ ] `trace.md` follows one malicious and one benign window back to the manifest session, the client log, the server SHA-256 check and the Zeek uids
- [ ] Every session in the ledger is `verified`, or its exclusion has a reason you can explain
- [ ] `missed_bytes` is 0 and transfers show bytes in both directions
- [ ] The local classifier ran on test sessions it never saw, and candidate misses are counted in recall
- [ ] Image digests, the plan file and the config are saved with the run

The pilot classifier numbers don't matter yet. With 16 attack episodes, the validation and test phases hold only a few each, so thresholds are unstable. The pilot proves the data path. The research runs are sized in `docs/protocol.md`.
