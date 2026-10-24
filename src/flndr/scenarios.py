"""Scenario planning and execution.

Three commands:

    python3 -m flndr.scenarios plan  PROFILE.yaml --out PLAN.yaml
    python3 -m flndr.scenarios content --plan PLAN.yaml --out DIR
    python3 -m flndr.scenarios run   PLAN.yaml --out DIR

``plan`` turns a workload profile plus a seed into a concrete, reviewable schedule.
``content`` writes the files the web service hands out. ``run`` executes the
schedule inside the client container and appends one manifest record per session.

This module deliberately depends only on the standard library and PyYAML, so the
client image stays small and the runner cannot import analysis code by accident.

The manifest records what was *intended* and what the client *observed*. It is not
the label. ``flndr.verify`` decides the observed label from independent evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

TRANSFER_KINDS = {"backup", "sync", "exfil"}
ALL_KINDS = TRANSFER_KINDS | {"web"}
LABELS = {"benign", "malicious"}
ATTACK_CASES = {"distinct", "overlapping", "matched"}

STORAGE_HOST = "storage.lab"
STORAGE_PORT = 8443
WEB_HOST = "web.lab"
WEB_PORT = 8443
CA_CERT = "/certs/ca.crt"


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def _rand_range(rng: random.Random, spec, as_int: bool = True):
    """Accept a fixed value or a [low, high] pair and draw from it."""
    if isinstance(spec, (list, tuple)):
        lo, hi = spec
        return rng.randint(lo, hi) if as_int else rng.uniform(lo, hi)
    return spec


def make_plan(profile: dict) -> dict:
    """Expand a workload profile into a schedule of sessions.

    Recurring workloads use ``every_s`` with ``jitter_s``. Episode style workloads
    (exfiltration) use ``count`` and are placed uniformly at random inside
    ``window_s`` (default: the whole run). Placement is driven by the profile seed,
    so the same profile and seed always produce the same plan.
    """
    rng = random.Random(profile["seed"])
    duration = float(profile["duration_s"])
    org_id, host_id = profile["org_id"], profile["host_id"]
    sessions: list[dict] = []

    for wl in profile["workloads"]:
        kind, label = wl["kind"], wl["label"]
        if kind not in ALL_KINDS:
            raise ValueError(f"workload {wl['name']}: unknown kind {kind}")
        if label not in LABELS:
            raise ValueError(f"workload {wl['name']}: unknown label {label}")
        if label == "malicious" and wl.get("attack_case") not in ATTACK_CASES:
            raise ValueError(f"workload {wl['name']}: malicious workloads need attack_case")

        start_s, end_s = wl.get("window_s", [0, duration])
        if profile.get("variant") == "late" and "late_window_s" in wl:
            # "late" variant: this workload only appears in the given (test) window
            start_s, end_s = wl["late_window_s"]
        if "every_s" in wl:
            times, t = [], start_s + float(wl.get("offset_s", 0))
            while t < end_s:
                times.append(max(0.0, t + rng.uniform(-wl.get("jitter_s", 0), wl.get("jitter_s", 0))))
                t += wl["every_s"]
        else:
            times = sorted(rng.uniform(start_s, end_s) for _ in range(wl["count"]))

        for t in times:
            s = {
                "workload": wl["name"],
                "kind": kind,
                "intended_label": label,
                "attack_case": wl.get("attack_case"),
                "planned_at_s": round(t, 3),
            }
            if kind in TRANSFER_KINDS:
                f = wl["files"]
                s.update(
                    account=wl["account"],
                    file_count=_rand_range(rng, f["count"]),
                    size_min=f["size"][0] if isinstance(f["size"], list) else f["size"],
                    size_max=f["size"][1] if isinstance(f["size"], list) else f["size"],
                    bwlimit=str(wl.get("bwlimit", "0")),
                    transfers=int(wl.get("transfers", 4)),
                    file_seed=rng.getrandbits(32),
                )
                if kind == "sync":
                    s["sync_pool"] = wl.get("sync_pool", f"{wl['name']}-pool")
            else:
                s.update(path=rng.choice(wl["paths"]))
            sessions.append(s)

    sessions.sort(key=lambda s: s["planned_at_s"])
    episode_n = 0
    for i, s in enumerate(sessions, 1):
        s["session_id"] = f"{profile['profile_id']}-s{i:05d}"
        if s["intended_label"] == "malicious":
            # One exfiltration session is one attack episode in the pilot.
            # Multi session episodes get explicit episode ids in later profiles.
            episode_n += 1
            s["episode_id"] = f"{profile['profile_id']}-e{episode_n:03d}"
        else:
            s["episode_id"] = None
        if s["kind"] == "sync":
            # Every session of a sync pool targets the same remote folder
            s["remote_path"] = f"{s['account']}-root/{host_id}/{s['sync_pool']}"
        elif s["kind"] in TRANSFER_KINDS:
            s["remote_path"] = f"{s['account']}-root/{host_id}/{s['session_id']}"

    return {
        "plan_id": profile["profile_id"],
        "variant": profile.get("variant", "full"),
        "profile_sha256": hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest(),
        "seed": profile["seed"],
        "org_id": org_id,
        "host_id": host_id,
        "duration_s": duration,
        "content": profile.get("content", {}),
        # Quiet time between two transfers, so their flows never interleave in the capture
        "min_transfer_gap_s": float(profile.get("min_transfer_gap_s", 15)),
        "sessions": sessions,
    }


def make_org_plans(profile: dict, variant: str) -> dict[str, dict]:
    """One plan per host of an organization profile (``hosts: [...]``).

    Each host gets its own seed, so hosts in one org run the same workloads on
    different schedules and file sizes. ``variant`` is ``full`` or ``late``.
    """
    if variant not in {"full", "late"}:
        raise ValueError("variant must be full or late")
    plans = {}
    for i, host in enumerate(profile["hosts"]):
        p = {k: v for k, v in profile.items() if k != "hosts"}
        p.update(host_id=host, variant=variant, seed=int(profile["seed"]) * 100 + i,
                 org_id=profile.get("org_id", profile["profile_id"]),
                 profile_id=f"{profile['profile_id']}-{variant}-{host.split('-')[-1]}")
        plans[host] = make_plan(p)
    return plans


# ---------------------------------------------------------------------------
# content for the web service
# ---------------------------------------------------------------------------

def write_content(plan: dict, out: Path, content_seed: int | None = None) -> None:
    """Write the files referenced by web sessions. Sizes come from plan['content'].

    With ``content_seed``, each file's size and bytes depend only on its path and
    the seed, so several plans can share one content folder without overwriting
    each other with different files.
    """
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(plan["seed"] + 1)
    sizes = plan.get("content", {}).get("sizes", {})
    for path in sorted({s["path"] for s in plan["sessions"] if s["kind"] == "web"}):
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        r = random.Random(f"{content_seed}:{path}") if content_seed is not None else rng
        size = int(sizes.get(path, r.randint(20_000, 2_000_000)))
        target.write_bytes(r.randbytes(size))


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_files(directory: Path, count: int, size_min: int, size_max: int, seed: int) -> list[dict]:
    """Synthetic incompressible files with neutral names. Content differs per session."""
    rng = random.Random(seed)
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for i in range(count):
        p = directory / f"doc_{i:04d}.bin"
        p.write_bytes(rng.randbytes(rng.randint(size_min, size_max)))
        files.append({"name": p.name, "size": p.stat().st_size, "sha256": _sha256(p)})
    return files


def _mutate_sync_pool(pool: Path, count: int, size_min: int, size_max: int, seed: int) -> list[dict]:
    """Incremental sync: rewrite ``count`` files in a persistent folder, return the changed ones."""
    rng = random.Random(seed)
    pool.mkdir(parents=True, exist_ok=True)
    existing = sorted(pool.glob("doc_*.bin"))
    if len(existing) < 50:  # first use: seed the pool, everything is new
        return _write_files(pool, 50, size_min, size_max, seed)
    changed = []
    for p in rng.sample(existing, min(count, len(existing))):
        p.write_bytes(rng.randbytes(rng.randint(size_min, size_max)))
        changed.append({"name": p.name, "size": p.stat().st_size, "sha256": _sha256(p)})
    return changed


class Runner:
    def __init__(self, plan: dict, out: Path, dry_run: bool = False):
        self.plan, self.out, self.dry_run = plan, out, dry_run
        self.client_ip = os.environ.get("FLNDR_CLIENT_IP", "")
        self.manifest = out / "manifest.jsonl"
        self._obscured: dict[str, str] = {}

    # rclone wants the password obscured inside a connection string
    def _obscure(self, account: str) -> str:
        if account not in self._obscured:
            pw = os.environ[f"FLNDR_PASS_{account.upper()}"]
            self._obscured[account] = subprocess.run(
                ["rclone", "obscure", pw], check=True, capture_output=True, text=True
            ).stdout.strip()
        return self._obscured[account]

    def _remote(self, account: str, path: str) -> str:
        return (
            f":webdav,url='https://{STORAGE_HOST}:{STORAGE_PORT}',vendor=other,"
            f"user={account},pass='{self._obscure(account)}':{path}"
        )

    def _append(self, record: dict) -> None:
        with self.manifest.open("a") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _transfer(self, s: dict, rec: dict) -> None:
        sid = s["session_id"]
        if s["kind"] == "sync":
            local = self.out / "sync" / s["sync_pool"]
            files = _mutate_sync_pool(local, s["file_count"], s["size_min"], s["size_max"], s["file_seed"])
            verb = "sync"
        else:
            local = self.out / "files" / sid
            files = _write_files(local, s["file_count"], s["size_min"], s["size_max"], s["file_seed"])
            verb = "copy"
        log = self.out / "logs" / f"{sid}.rclone.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        if not self.dry_run:
            cmd = [
                "rclone", verb, str(local), self._remote(s["account"], s["remote_path"]),
                "--ca-cert", CA_CERT,             # trust the lab CA, validate TLS normally
                "--bwlimit", s["bwlimit"],        # shapes transfer rate; 0 means unlimited
                "--transfers", str(s["transfers"]),
                "--log-file", str(log), "--log-level", "INFO", "--use-json-log",
            ]
        rec.update(
            files=files,
            bytes_expected=sum(f["size"] for f in files),
            remote_path=s["remote_path"],
            server_host=STORAGE_HOST,
            server_ip=socket.gethostbyname(STORAGE_HOST) if not self.dry_run else None,
            server_port=STORAGE_PORT,
            client_log=str(log.relative_to(self.out)),
        )
        rec["start_ts"] = time.time()
        rc = 0 if self.dry_run else subprocess.run(cmd).returncode
        rec["end_ts"] = time.time()
        rec["exit_code"] = rc

    def _web(self, s: dict, rec: dict) -> None:
        url = f"https://{WEB_HOST}:{WEB_PORT}/{s['path']}"
        cmd = ["curl", "--cacert", CA_CERT, "-sS", "-o", "/dev/null", "-w", "%{size_download}", url]
        rec.update(
            url_path=s["path"], server_host=WEB_HOST, server_port=WEB_PORT,
            server_ip=socket.gethostbyname(WEB_HOST) if not self.dry_run else None,
        )
        rec["start_ts"] = time.time()
        if self.dry_run:
            rc, out = 0, "0"
        else:
            p = subprocess.run(cmd, capture_output=True, text=True)
            rc, out = p.returncode, p.stdout.strip()
        rec["end_ts"] = time.time()
        rec["exit_code"] = rc
        rec["bytes_received"] = int(out) if out.isdigit() else None

    def run(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        meta = {
            "plan_id": self.plan["plan_id"],
            "profile_sha256": self.plan["profile_sha256"],
            "run_start_ts": t0,
            "client_ip": self.client_ip,
            "rclone_version": None if self.dry_run else subprocess.run(
                ["rclone", "version"], capture_output=True, text=True).stdout.splitlines()[0],
        }
        (self.out / "run.json").write_text(json.dumps(meta, indent=2))

        gap = float(self.plan.get("min_transfer_gap_s", 15))
        last_transfer_end = None
        total = len(self.plan["sessions"])
        for n, s in enumerate(self.plan["sessions"], 1):
            due = t0 + s["planned_at_s"]
            if s["kind"] in TRANSFER_KINDS and last_transfer_end is not None:
                due = max(due, last_transfer_end + gap)
            wait = due - time.time()
            if wait > 0 and not self.dry_run:
                time.sleep(wait)
            rec = {
                "plan_id": self.plan["plan_id"],
                "session_id": s["session_id"],
                "org_id": self.plan["org_id"],
                "host_id": self.plan["host_id"],
                "client_ip": self.client_ip,
                "kind": s["kind"],
                "workload": s["workload"],
                "intended_label": s["intended_label"],
                "attack_case": s["attack_case"],
                "episode_id": s["episode_id"],
                "account": s.get("account"),
                "planned_ts": t0 + s["planned_at_s"],
            }
            try:
                if s["kind"] in TRANSFER_KINDS:
                    self._transfer(s, rec)
                else:
                    self._web(s, rec)
                rec["runner_status"] = "completed" if rec["exit_code"] == 0 else "client_error"
            except Exception as exc:  # recorded, never silently dropped
                rec.setdefault("start_ts", time.time())
                rec.setdefault("end_ts", time.time())
                rec["exit_code"] = None
                rec["runner_status"] = "runner_error"
                rec["error"] = f"{type(exc).__name__}: {exc}"
            self._append(rec)
            if s["kind"] in TRANSFER_KINDS:
                last_transfer_end = rec["end_ts"]
            if not self.dry_run:
                elapsed = (time.time() - t0) / 60
                print(f"[{elapsed:6.1f} min] {n:>4}/{total} {s['kind']:<6} {s['session_id']} "
                      f"{rec['runner_status']} {rec['end_ts'] - rec['start_ts']:.1f}s", flush=True)
            if s["kind"] in TRANSFER_KINDS and s["kind"] != "sync":
                shutil.rmtree(self.out / "files" / s["session_id"], ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flndr.scenarios", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="expand a workload profile into a schedule")
    p.add_argument("profile", type=Path)
    p.add_argument("--out", type=Path, required=True)
    po = sub.add_parser("plan-org", help="expand an organization profile into one plan per host")
    po.add_argument("profile", type=Path)
    po.add_argument("--variant", choices=["full", "late"], required=True)
    po.add_argument("--out-root", type=Path, required=True, help="writes <out-root>/<host>/plan.yaml")
    c = sub.add_parser("content", help="write web service content for one or more plans")
    c.add_argument("--plan", type=Path, required=True, action="append")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--seed", type=int, default=None, help="shared content seed (multi org runs)")
    r = sub.add_parser("run", help="execute a plan (inside the client container)")
    r.add_argument("plan", type=Path)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--dry-run", action="store_true", help="no network, no waiting; for testing")
    a = ap.parse_args(argv)

    if a.cmd == "plan":
        plan = make_plan(yaml.safe_load(a.profile.read_text()))
        a.out.write_text(yaml.safe_dump(plan, sort_keys=False))
        n = len(plan["sessions"])
        mal = sum(s["intended_label"] == "malicious" for s in plan["sessions"])
        print(f"{n} sessions, {mal} malicious, written to {a.out}")
    elif a.cmd == "plan-org":
        plans = make_org_plans(yaml.safe_load(a.profile.read_text()), a.variant)
        for host, plan in plans.items():
            d = a.out_root / host
            d.mkdir(parents=True, exist_ok=True)
            (d / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
            n = len(plan["sessions"])
            mal = sum(s["intended_label"] == "malicious" for s in plan["sessions"])
            print(f"{host}: {n} sessions, {mal} malicious, written to {d / 'plan.yaml'}")
    elif a.cmd == "content":
        for plan_path in a.plan:
            write_content(yaml.safe_load(plan_path.read_text()), a.out, a.seed)
    else:
        Runner(yaml.safe_load(a.plan.read_text()), a.out, dry_run=a.dry_run).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
