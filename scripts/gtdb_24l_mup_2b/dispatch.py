"""Dynamic idle-GPU LPT dispatcher for gtdb-24l-mup-2b-v1 on vivace GPUs 0,1,2,4.

Yields GPU priority to any PENDING_IDLE_GPU job in realism-distance-diag-v1 so the ~1.5h
distance/diagnosis generation study finishes first, then immediately sweeps all 7 24L 2B models.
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
STUDY = "gtdb-24l-mup-2b-v1"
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


def realism_pending_models() -> list[str]:
    mpath = ROOT / "reports/realism-distance-diag-v1/models.json"
    if not mpath.exists() or (ROOT / "logs/realism-distance-diag-v1/STOP").exists():
        return []
    models = read(mpath)["models"]
    r_out = ROOT / "reports/realism-distance-diag-v1"
    r_log = ROOT / "logs/realism-distance-diag-v1"
    pending = []
    for mid in models:
        if (r_out / mid / "complete.json").exists():
            continue
        if held(r_log / f"{mid}.lock"):
            continue
        st_f = r_log / f"{mid}.status"
        if st_f.exists() and st_f.read_text().strip() == "FAILED":
            continue
        pending.append(mid)
    return pending


def main() -> None:
    host = socket.gethostname().split(".")[0]
    assert host in ("vivace", "allegro"), host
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
    assert cells, host
    gpu_ids = [0, 1, 2, 4] if host == "vivace" else [0, 1, 2]
    assignments: dict[str, dict] = {}

    while True:
        r_pending = realism_pending_models() if host == "vivace" else []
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
            if r_pending:
                states[n] = "READY_YIELDING_TO_REALISM_DIAG"
                continue
            ready_pending.append(n)
            states[n] = "PENDING_IDLE_GPU"

        if ready_pending and not r_pending and not (LOG / "STOP").exists():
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
                        ["bash", "scripts/gtdb_24l_mup_2b/worker.sh", n, str(gpu), str(c["width"])],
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
                "status": "ALL_HOST_CELLS_VERIFIED" if done else ("YIELDING_TO_REALISM_DIAG" if r_pending else "RUNNING"),
                "pending_realism_models": r_pending,
                "cells": states,
                "assignments": assignments,
            },
        )
        if done:
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
