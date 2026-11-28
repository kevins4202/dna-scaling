"""Polite idle-GPU dispatcher for gtdb-24l-mup-500m-lr-v1 on allegro GPUs 0,1,2.

Yields GPU priority to any PENDING_IDLE_GPU model in bench-24l-mup-2b-v1 on allegro,
then launches 24L w256 500M-token LR tests (1.5e-3, 2.5e-3, 1.0e-3) on freed GPUs.
"""
from pathlib import Path
import datetime
import fcntl
import json
import os
import socket
import subprocess
import time

ROOT = Path("/home/ksong37/cis6200")
STUDY = "gtdb-24l-mup-500m-lr-v1"
OUT = ROOT / "reports" / STUDY
LOG = ROOT / "logs" / STUDY


def read(p: Path):
    return json.loads(p.read_text())


def write(p: Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2) + "\n")
    tmp.replace(p)


def held(path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
        return False


def gpu_is_idle(gpu: int) -> bool:
    if held(ROOT / "logs/research" / f"gpu-{gpu}.lock"):
        return False
    active = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    mem, util = map(
        int,
        subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().split(","),
    )
    return (not active) and mem < 1000 and util < 10


def bench_pending_models() -> list[str]:
    mpath = ROOT / "reports/bench-24l-mup-2b-v1/models.json"
    if not mpath.exists() or (ROOT / "logs/bench-24l-mup-2b-v1/STOP").exists():
        return []
    models = read(mpath)["models"]
    b_out = ROOT / "reports/bench-24l-mup-2b-v1"
    b_log = ROOT / "logs/bench-24l-mup-2b-v1"
    pending = []
    for mid, item in models.items():
        if item.get("host") != "allegro":
            continue
        if (b_out / mid / "complete.json").exists():
            continue
        if held(b_log / f"{mid}.lock"):
            continue
        st_f = b_log / f"{mid}.status"
        if st_f.exists() and st_f.read_text().strip() == "FAILED":
            continue
        pending.append(mid)
    return pending


def main() -> None:
    host = socket.gethostname().split(".")[0]
    assert host == "allegro", host
    LOG.mkdir(parents=True, exist_ok=True)
    lock = (LOG / "dispatch-allegro.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cases = dict(sorted(read(OUT / "cases.json").items(), key=lambda kv: kv[1]["priority"]))
    gpu_ids = [0, 1, 2]
    assignments = {}

    while True:
        b_pending = bench_pending_models()
        states = {}
        ready = []
        for n in cases:
            if (OUT / n / "complete.json").exists():
                states[n] = "VERIFIED_COMPLETE"
                continue
            if held(LOG / f"{n}.lock"):
                states[n] = "RUNNING"
                continue
            st_f = LOG / f"{n}.status"
            st = st_f.read_text().strip() if st_f.exists() else None
            if st == "FAILED" or (OUT / n / "numerical-failure.json").exists():
                states[n] = "FAILED"
                continue
            if b_pending:
                states[n] = "YIELDING_TO_BENCH"
                continue
            ready.append(n)
            states[n] = "PENDING_IDLE_GPU"

        if ready and not b_pending and not (LOG / "STOP").exists():
            for gpu in gpu_ids:
                if not ready:
                    break
                if not gpu_is_idle(gpu):
                    continue
                n = ready.pop(0)
                with (LOG / f"{n}-worker.log").open("ab") as f:
                    child = subprocess.Popen(
                        ["bash", "scripts/gtdb_24l_mup_500m_lr/worker.sh", n, str(gpu)],
                        cwd=str(ROOT),
                        stdin=subprocess.DEVNULL,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        close_fds=True,
                    )
                assignments[n] = {"pid": child.pid, "gpu": gpu, "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
                states[n] = {"status": "LAUNCHED", "pid": child.pid, "gpu": gpu}
                time.sleep(2)

        done = all(v == "VERIFIED_COMPLETE" for v in states.values())
        write(
            OUT / "dispatch-allegro.json",
            {
                "host": host,
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "pid": os.getpid(),
                "status": "ALL_CELLS_VERIFIED" if done else ("YIELDING_TO_BENCH" if b_pending else "RUNNING"),
                "pending_bench_models": b_pending,
                "cells": states,
                "assignments": assignments,
            },
        )
        if done:
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
