"""Dynamic idle-GPU dispatcher for bench-24l-mup-2b-v1 on vivace (GPUs 0,1,2,4) and allegro (GPUs 0,1,2).

Yields GPU priority to any PENDING_IDLE_GPU cell in gtdb-24l-mup-2b-v1 on the same host,
then immediately benchmarks each 24L 2B model across ALL 4 suites + 3kb Distance/Diagnosis as soon as it finishes.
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
STUDY = "bench-24l-mup-2b-v1"
OUT = ROOT / "reports" / STUDY
LOG = ROOT / "logs" / STUDY
TRAIN_STUDY = "gtdb-24l-mup-2b-v1"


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


def training_pending_cells(host: str) -> list[str]:
    cases_path = ROOT / "reports" / TRAIN_STUDY / "cases.json"
    if not cases_path.exists() or (ROOT / "logs" / TRAIN_STUDY / "STOP").exists():
        return []
    cases = read(cases_path)
    t_out = ROOT / "reports" / TRAIN_STUDY
    t_log = ROOT / "logs" / TRAIN_STUDY
    pending = []
    for name, c in cases.items():
        if c.get("host") != host:
            continue
        folder = t_out / f"w{c['width']}" / name
        if (folder / "complete.json").exists():
            continue
        if held(t_log / f"{name}.lock"):
            continue
        st_f = t_log / f"{name}.status"
        st = st_f.read_text().strip() if st_f.exists() else None
        if st == "FAILED" or (folder / "numerical-failure.json").exists():
            continue
        pending.append(name)
    return pending


def source_ready(item: dict) -> bool:
    return (
        (ROOT / item["source_complete"]).exists()
        and (ROOT / item["checkpoint_receipt"]).exists()
        and (ROOT / item["validation_endpoint"]).exists()
        and (ROOT / item["checkpoint_dir"] / f"global_step{item['step']}" / "mp_rank_00_model_states.pt").exists()
    )


def main() -> None:
    host = socket.gethostname().split(".")[0]
    assert host in ("vivace", "allegro"), host
    LOG.mkdir(parents=True, exist_ok=True)
    lock = (LOG / f"dispatch-{host}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = read(OUT / "models.json")
    models = {
        k: v
        for k, v in sorted(manifest["models"].items(), key=lambda kv: kv[1]["priority"])
        if v["host"] == host
    }
    assert models, host
    gpu_ids = [0, 1, 2, 4] if host == "vivace" else [0, 1, 2]
    assignments: dict[str, dict] = {}

    while True:
        pending_train = training_pending_cells(host)
        states = {}
        ready = []
        for mid, item in models.items():
            if (OUT / mid / "complete.json").exists():
                states[mid] = "VERIFIED_COMPLETE"
                continue
            if held(LOG / f"{mid}.lock"):
                states[mid] = "RUNNING"
                continue
            st_f = LOG / f"{mid}.status"
            st = st_f.read_text().strip() if st_f.exists() else None
            if st == "FAILED":
                states[mid] = "FAILED"
                continue
            if not source_ready(item):
                states[mid] = "WAITING_FOR_TRAINING_COMPLETE"
                continue
            if pending_train:
                states[mid] = "READY_YIELDING_TO_TRAINING"
                continue
            ready.append(mid)
            states[mid] = "PENDING_IDLE_GPU"

        if ready and not pending_train and not (LOG / "STOP").exists():
            for gpu in gpu_ids:
                if not ready:
                    break
                if not gpu_is_idle(gpu):
                    continue
                mid = ready.pop(0)
                with (LOG / f"{mid}-worker.log").open("ab") as f:
                    child = subprocess.Popen(
                        ["bash", "scripts/bench_24l_mup_2b/worker.sh", mid, str(gpu)],
                        cwd=str(ROOT),
                        stdin=subprocess.DEVNULL,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        close_fds=True,
                    )
                assignments[mid] = {
                    "pid": child.pid,
                    "gpu": gpu,
                    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
                states[mid] = {"status": "LAUNCHED", "pid": child.pid, "gpu": gpu}
                time.sleep(2)

        done = all(v == "VERIFIED_COMPLETE" for v in states.values())
        write(
            OUT / f"dispatch-{host}.json",
            {
                "host": host,
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "pid": os.getpid(),
                "status": "ALL_MODELS_COMPLETE" if done else ("YIELDING_TO_TRAINING" if pending_train else "RUNNING"),
                "pending_training_cells": pending_train,
                "models": states,
                "assignments": assignments,
            },
        )
        if done:
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
