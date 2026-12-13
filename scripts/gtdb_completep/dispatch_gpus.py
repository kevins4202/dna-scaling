"""Dynamic idle-GPU priority dispatcher with explicit GPU list for any gtdb-completep-* study."""
from pathlib import Path
import argparse
import datetime
import fcntl
import json
import os
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("study")
    parser.add_argument("--gpus", default="3,5,6,7,0,1,2,4")
    args = parser.parse_args()

    study = args.study
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    out = ROOT / "reports" / study
    log = ROOT / "logs" / study
    host = socket.gethostname().split(".")[0]
    assert host in ("vivace", "allegro"), host

    log.mkdir(parents=True, exist_ok=True)
    lock = (log / f"dispatch-{host}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = read(out / "protocol.json")
    assert protocol["launch_allowed"]
    cells = {
        n: c
        for n, c in sorted(protocol["cases"].items(), key=lambda kv: kv[1]["priority"])
        if c["host"] == host
    }
    assert cells, host
    assignments: dict[str, dict] = {}

    while True:
        states = {}
        ready_pending = []
        for n, c in cells.items():
            lw = f"L{c['layers']}-w{c['width']}"
            folder = out / lw / n
            if (folder / "complete.json").exists():
                states[n] = "VERIFIED_COMPLETE"
                continue
            if held(log / f"{n}.lock"):
                states[n] = "RUNNING"
                continue
            st_file = log / f"{n}.status"
            st = st_file.read_text().strip() if st_file.exists() else None
            if st == "FAILED" or (folder / "numerical-failure.json").exists():
                states[n] = {"status": "REVIEW_REQUIRED", "worker_status": st}
                continue
            ready_pending.append(n)
            states[n] = "PENDING_IDLE_GPU"

        if ready_pending and not (log / "STOP").exists():
            for gpu in gpu_ids:
                if not ready_pending:
                    break
                if not gpu_is_idle(gpu):
                    continue
                n = ready_pending.pop(0)
                c = cells[n]
                wlog = log / f"{n}-worker.log"
                with wlog.open("ab") as f:
                    child = subprocess.Popen(
                        ["bash", "scripts/gtdb_completep/worker.sh", study, n, str(gpu), str(c["layers"]), str(c["width"])],
                        cwd=str(ROOT),
                        stdin=subprocess.DEVNULL,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        close_fds=True,
                    )
                assignments[n] = {
                    "pid": child.pid,
                    "gpu": gpu,
                    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
                states[n] = {"status": "LAUNCHED", "pid": child.pid, "gpu": gpu}
                time.sleep(2)

        done = all(v == "VERIFIED_COMPLETE" for v in states.values())
        write(
            out / f"dispatch-{host}.json",
            {
                "study": study,
                "host": host,
                "gpus": gpu_ids,
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "pid": os.getpid(),
                "status": "ALL_HOST_CELLS_VERIFIED" if done else "RUNNING",
                "cells": states,
                "assignments": assignments,
            },
        )
        if done:
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
