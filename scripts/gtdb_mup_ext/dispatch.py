"""Dynamic idle-GPU dispatcher for gtdb-official-mup-ext-v1 (respects all GPU/trial locks)."""
from pathlib import Path
import datetime
import fcntl
import json
import os
import socket
import subprocess
import time

ROOT = Path("/home/ksong37/cis6200")
STUDY = "gtdb-official-mup-ext-v1"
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


def branch_dependency_ready(cell: dict) -> bool:
    if cell["schedule"] != "wsd_decay":
        return True
    trunk_dir = OUT / f"w{cell['width']}" / cell["trunk_cell"]
    receipt = trunk_dir / f"step{cell['start_step']}-checkpoint.json"
    smoke_done = OUT / f"w{cell['width']}" / ("smoke-recipe33-" + cell["trunk_cell"]) / "complete.json"
    return receipt.exists() and smoke_done.exists()


def main() -> None:
    host = socket.gethostname().split(".")[0]
    LOG.mkdir(parents=True, exist_ok=True)
    lock = (LOG / f"dispatch-{host}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = read(OUT / "protocol.json")
    assert protocol["launch_allowed"]
    cells = {
        n: c
        for n, c in sorted(protocol["cases"].items(), key=lambda kv: kv[1]["priority"])
        if c["host"] == host
    }
    assert cells, f"No cells assigned to host {host}"
    gpu_ids = [0, 1, 2, 4] if host == "vivace" else list(range(8))
    assignments: dict[str, dict] = {}

    while True:
        states = {}
        ready_pending = []
        for n, c in cells.items():
            folder = OUT / f"w{c['width']}" / n
            if (folder / "complete.json").exists():
                states[n] = "VERIFIED_COMPLETE"
                continue
            if held(LOG / f"{n}.lock"):
                states[n] = "RUNNING"
                continue
            st_file = LOG / f"{n}.status"
            st = st_file.read_text().strip() if st_file.exists() else None
            if st == "FAILED" or (folder / "numerical-failure.json").exists():
                states[n] = {"status": "REVIEW_REQUIRED", "worker_status": st}
                continue
            if not branch_dependency_ready(c):
                states[n] = f"WAITING_FOR_TRUNK_STEP_{c['start_step']}"
                continue
            ready_pending.append(n)
            states[n] = "PENDING_IDLE_GPU"

        if ready_pending and not (LOG / "STOP").exists():
            for gpu in gpu_ids:
                if not ready_pending:
                    break
                if not gpu_is_idle(gpu):
                    continue
                n = ready_pending.pop(0)
                c = cells[n]
                wlog = LOG / f"{n}-worker.log"
                with wlog.open("ab") as f:
                    child = subprocess.Popen(
                        ["bash", "scripts/gtdb_mup_ext/worker.sh", n, str(gpu), str(c["width"])],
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
            OUT / f"dispatch-{host}.json",
            {
                "host": host,
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "pid": os.getpid(),
                "status": "ALL_HOST_CELLS_VERIFIED" if done else "RUNNING",
                "cells": states,
                "assignments": assignments,
            },
        )
        if done:
            break
        time.sleep(5)


if __name__ == "__main__":
    main()
