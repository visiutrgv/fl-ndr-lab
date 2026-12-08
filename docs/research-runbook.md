# Research runbook: three organizations, six deployments

Follows Milestone 1. Everything runs on VM 102, one organization per Docker network.

## 1. Resize the VM (on `pve`, one time)

The pilot used 4 vCPU and 8 GB. Three orgs with nine concurrent client hosts need more headroom.

```bash
qm set 102 --cores 8 --memory 16384
qm reboot 102
```

- `--cores 8 --memory 16384`: 8 vCPU, 16 GB. Still well inside the host's 36 threads and 92 GB alongside the always-on guests; check with `free -g` first and shut down a session-only guest if needed.
- A reboot applies the change. Wait a minute, then `ssh flndr`.

## 2. Certificates for the research stack (in the VM, one time)

The research stack has its own `certs/` and `secrets.env`. Reuse the pilot's certificate script.

```bash
cd ~/fl-ndr-lab/lab/research
cp ../pilot/gen-certs.sh .
./gen-certs.sh
cat certs/ca.key.REMOVE-ME   # save to Bitwarden
rm certs/ca.key.REMOVE-ME
```

- Same two accounts (`backup`, `drop`) and the same `storage.lab` / `web.lab` names, which every org network resolves to its own service address. The storage and web certificates already carry both names and the service IPs (`gen-certs.sh` issues them for the pilot subnet; the research services use names via `--add-host`, so the name on the certificate is what matters).

## 3. Build the client image (once)

The research stack reuses the pilot client image.

```bash
cd ~/fl-ndr-lab/lab/pilot
RUN_ID=build docker compose build client
```

- `RUN_ID=build` just satisfies the compose file; nothing is run. This produces `flndr-pilot-client`, which `run-research.sh` launches.

## 4. Install PyTorch (once)

Research runs use the PyTorch model (`model: torch` in `configs/research.yaml`).

```bash
cd ~/fl-ndr-lab
. .venv/bin/activate
pip install -e '.[torch]'
pytest -q
```

- The CPU wheel is a few hundred MB. `pytest` should now run the PyTorch tests instead of skipping them.

## 5. Run the six deployments

Two variants (`full`, `late`) times three seeds (`s1`, `s2`, `s3`). Each takes about 16 hours, so run them back to back in `tmux`, or a few per night.

```bash
cd ~/fl-ndr-lab/lab/research
chmod +x run-research.sh
tmux new -s research
./run-research.sh full s1 full-s1
```

- Arguments: `<variant> <seed_label> <RUN_ID>`. Keep `RUN_ID` equal to `<variant>-<seed_label>`.
- The script writes plans per host, starts the shared services and the three captures, launches nine client runs at once, waits for all of them, then stops the captures and reports any dropped packets.
- Detach with `Ctrl+B` then `D`. Watch progress: `tail -f` any host's manifest, or `docker ps` to see the nine `client-*` containers.

Run the rest the same way:

```bash
./run-research.sh full s2 full-s2
./run-research.sh full s3 full-s3
./run-research.sh late s1 late-s1
./run-research.sh late s2 late-s2
./run-research.sh late s3 late-s3
```

## 6. Zeek per org, per deployment

For each deployment folder and each org:

```bash
cd ~/fl-ndr-lab/runs/full-s1
for org in org-a org-b org-c; do
  docker run --rm -v "$PWD/$org":/data -w /data/zeek zeek/zeek:lts \
    zeek -C -r /data/captures/$org.pcap LogAscii::use_json=T
done
sudo chown -R $USER .
```

- One Zeek run per org, writing `runs/full-s1/<org>/zeek/conn.log`.
- Check drops are zero: `python -c "import json;print(sum(json.loads(l).get('missed_bytes',0) for l in open('org-a/zeek/conn.log')))"`. The 128 MB capture buffer should keep this at 0; if not, note it and the verifier will record minor gaps as warnings.

## 7. Report per deployment

```bash
cd ~/fl-ndr-lab
. .venv/bin/activate
python -m flndr.research runs/full-s1 --config configs/research.yaml
```

- Runs local, FedAvg and FedRep across the three orgs and writes `runs/full-s1/report/results.csv`.
- Prints the per org, per method table: this is where negative transfer (FedRep vs local, FedAvg vs local) shows up.

## 8. The transfer test (full vs late)

The primary comparison (H1 to H3) needs the peer observed condition: the target from a **late** deployment, its peers from the **full** deployment of the same seed. `flndr.transfer` builds it from data already on disk, no new traffic:

```bash
python -m flndr.transfer runs --seeds s1 --config configs/research.yaml | tee runs/transfer-s1.txt
```

- Rotates the target over org-a, org-b and org-c and writes `runs/transfer-<a|b|c>-<seed>/report/` (`results.csv`, `per_case.csv`).
- Every target must print `local row matches`: local training never sees peers, so the target's local row must equal its row in `runs/late-<seed>`. If it does not, the script exits non zero; do not use that output.
- Add `s2 s3` to `--seeds` once `late-s2` and `late-s3` are graded.

## 8b. Pool and publish

```bash
python -m flndr.pool runs --out reports/generated
```

- Pools every graded deployment and transfer combination over seeds and writes the CSVs and LaTeX tables that `reports/milestone2.tex` includes. Rates are per **simulated** host-day (protocol section 5).
- `lab/research/publish.sh` runs the same command, commits `reports/generated` and pushes it (`PUBLISH_BRANCH`, default `milestone2`). `PUBLISH=1 ./run-all.sh ...` calls it after each graded deployment. It needs push rights for the repo on the VM.

## 8c. A deployment that was started more than once

If a deployment folder holds records from more than one start, `flndr.research` refuses it (duplicate session ids). `lab/research/repair-manifest.py runs/<id>` keeps only records that start at or after each host's `run_start_ts` (the last start), checks every planned session is present once, and keeps the originals as `manifest.jsonl.pre-repair`. Dry run first, then `--apply`. This was used once, for `full-s2` (three starts on 2026-10-25); `run-all.sh` now moves a partial deployment aside before a restart.

## 9. Freeze before test

Per the protocol, choose every hyperparameter and threshold on validation, across all deployments, **before** opening the test phase. The report opens test as soon as it runs, so treat the first full report on real data as the frozen run: do not change code or config and rerun to chase a better test number. If something needs fixing, fix it, then regenerate or clearly mark the run as exploratory.
