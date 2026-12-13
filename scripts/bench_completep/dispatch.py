"""Dynamic idle-GPU dispatcher for any bench-completep-* study on explicit GPU list."""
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


def source_ready(item: dict) -> bool:
    return (
        (ROOT / item["source_complete"]).exists()
        and (ROOT / item["checkpoint_receipt"]).exists()
        and (ROOT / item["validation_endpoint"]).exists()
        and (ROOT / item["checkpoint_dir"] / f"global_step{item['step']}" / "mp_rank_00_model_states.pt").exists()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("study")
    parser.add_argument("--gpus", default="5,6,7")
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
    manifest = read(out / "models.json")
    models = {
        k: v
        for k, v in sorted(manifest["models"].items(), key=lambda kv: kv[1]["priority"])
        if v["host"] == host
    }
    assert models, host
    assignments: dict[str, dict] = {}

    while True:
        states = {}
        ready = []
        for mid, item in models.items():
            if (out / mid / "complete.json").exists():
                states[mid] = "VERIFIED_COMPLETE"
                continue
            if held(log / f"{mid}.lock"):
                states[mid] = "RUNNING"
                continue
            st_f = log / f"{mid}.status"
            st = st_f.read_text().strip() if st_f.exists() else None
            if st == "FAILED":
                states[mid] = "FAILED"
                continue
            if not source_ready(item):
                states[mid] = "WAITING_FOR_TRAINING_COMPLETE"
                continue
            ready.append(mid)
            states[mid] = "PENDING_IDLE_GPU"

        if ready and not (log / "STOP").exists():
            for gpu in gpu_ids:
                if not ready:
                    break
                if not gpu_is_idle(gpu):
                    continue
                mid = ready.pop(0)
                with (log / f"{mid}-worker.log").open("ab") as f:
                    child = subprocess.Popen(
                        ["bash", "scripts/bench_completep/worker.sh", study, mid, str(gpu)],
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
            out / f"dispatch-{host}.json",
            {
                "study": study,
                "host": host,
                "gpus": gpu_ids,
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "pid": os.getpid(),
                "status": "ALL_MODELS_COMPLETE" if done else "RUNNING",
                "models": states,
                "assignments": assignments,
            },
        )
        if done:
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
