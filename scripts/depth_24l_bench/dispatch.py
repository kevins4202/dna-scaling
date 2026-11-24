"""Dynamic idle-GPU dispatcher for depth-24l-bench-v1 on vivace GPUs 0,1,2,4."""
from pathlib import Path
import datetime
import fcntl
import json
import os
import socket
import subprocess
import time

ROOT = Path("/home/ksong37/cis6200")
STUDY = "depth-24l-bench-v1"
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


def source_ready(item: dict) -> bool:
    return (
        (ROOT / item["checkpoint_receipt"]).exists()
        and (ROOT / item["validation_endpoint"]).exists()
        and (ROOT / item["checkpoint_dir"] / f"global_step{item['step']}" / "mp_rank_00_model_states.pt").exists()
    )


def main() -> None:
    host = socket.gethostname().split(".")[0]
    assert host == "vivace"
    LOG.mkdir(parents=True, exist_ok=True)
    lock = (LOG / f"dispatch-{host}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = read(OUT / "models.json")
    models = dict(sorted(manifest["models"].items(), key=lambda kv: kv[1]["priority"]))
    gpu_ids = [0, 1, 2, 4]
    assignments: dict[str, dict] = {}

    while True:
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
                states[mid] = "WAITING_FOR_CHECKPOINT_STAGING"
                continue
            ready.append(mid)
            states[mid] = "PENDING_IDLE_GPU"

        if ready and not (LOG / "STOP").exists():
            for gpu in gpu_ids:
                if not ready:
                    break
                if not gpu_is_idle(gpu):
                    continue
                mid = ready.pop(0)
                with (LOG / f"{mid}-worker.log").open("ab") as f:
                    child = subprocess.Popen(
                        ["bash", "scripts/depth_24l_bench/worker.sh", mid, str(gpu)],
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
                "status": "ALL_MODELS_COMPLETE" if done else "RUNNING",
                "models": states,
                "assignments": assignments,
            },
        )
        if done:
            break
        time.sleep(10)


if __name__ == "__main__":
    main()
