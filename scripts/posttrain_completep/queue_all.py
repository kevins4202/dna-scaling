"""Dependency-aware dynamic idle-GPU queue for CIS 6200 Topic 5 post-training & decoding study on vivace.

Peacefully shares logs/research/gpu-*.lock with all other dispatchers and never touches busy GPUs.
"""
from __future__ import annotations
import argparse
import datetime
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "posttrain-completep-12l-w1024-v1"
OUT = ROOT / "reports" / STUDY
LOG = ROOT / "logs" / STUDY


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


JOBS = [
    {
        "name": "stage1_bon_seq",
        "script": "scripts/posttrain_completep/stage1_decoding.py",
        "cfg": f"{STUDY}/stage1_bon_seq.yml",
        "done_file": OUT / "stage1_decoding/bon_seq_summary.json",
        "deps": [],
        "env": {"POSTTRAIN_STAGE1_MODE": "bon_seq"},
    },
    {
        "name": "stage2_dpo_full",
        "script": "scripts/posttrain_completep/stage2_dpo.py",
        "cfg": f"{STUDY}/stage2_dpo_full.yml",
        "done_file": OUT / "stage2_dpo/dpo_full_b0p05_train_summary.json",
        "deps": [],
        "env": {"POSTTRAIN_REWARD_MODE": "full", "DPO_BETA": "0.05"},
    },
    {
        "name": "stage3_grpo_full",
        "script": "scripts/posttrain_completep/stage3_grpo.py",
        "cfg": f"{STUDY}/stage3_grpo_full.yml",
        "done_file": OUT / "stage3_grpo/grpo_full_kl0p1_train_summary.json",
        "deps": [],
        "env": {"POSTTRAIN_REWARD_MODE": "full", "GRPO_BETA_KL": "0.1", "GRPO_BASE_LR": "2e-5"},
    },
    {
        "name": "stage2_dpo_gc_only",
        "script": "scripts/posttrain_completep/stage2_dpo.py",
        "cfg": f"{STUDY}/stage2_dpo_gc_only.yml",
        "done_file": OUT / "stage2_dpo/dpo_gc_only_b0p05_train_summary.json",
        "deps": ["stage2_dpo_full"],
        "env": {"POSTTRAIN_REWARD_MODE": "gc_only", "DPO_BETA": "0.05"},
    },
    {
        "name": "stage1_topp095",
        "script": "scripts/posttrain_completep/stage1_decoding.py",
        "cfg": f"{STUDY}/stage1_topp095.yml",
        "done_file": OUT / "stage1_decoding/topp095_summary.json",
        "deps": [],
        "env": {"POSTTRAIN_STAGE1_MODE": "topp095"},
    },
    {
        "name": "stage1_temp09",
        "script": "scripts/posttrain_completep/stage1_decoding.py",
        "cfg": f"{STUDY}/stage1_temp09.yml",
        "done_file": OUT / "stage1_decoding/temp09_summary.json",
        "deps": [],
        "env": {"POSTTRAIN_STAGE1_MODE": "temp09"},
    },
    {
        "name": "stage1_bon_chunk_full",
        "script": "scripts/posttrain_completep/stage1_decoding.py",
        "cfg": f"{STUDY}/stage1_bon_chunk_full.yml",
        "done_file": OUT / "stage1_decoding/bon_chunk_full_n4_summary.json",
        "deps": [],
        "env": {"POSTTRAIN_STAGE1_MODE": "bon_chunk", "POSTTRAIN_REWARD_MODE": "full", "POSTTRAIN_CHUNK_N": "4"},
    },
    {
        "name": "stage4_eval_dpo_full",
        "script": "scripts/posttrain_completep/stage4_eval.py",
        "cfg": f"{STUDY}/stage4_eval_dpo_full.yml",
        "done_file": OUT / "stage4_eval/dpo_full_b0p05/complete.json",
        "deps": ["stage2_dpo_full"],
        "train_summary": OUT / "stage2_dpo/dpo_full_b0p05_train_summary.json",
        "env": {"POSTTRAIN_EVAL_TAG": "dpo_full_b0p05"},
    },
    {
        "name": "stage4_eval_dpo_gc_only",
        "script": "scripts/posttrain_completep/stage4_eval.py",
        "cfg": f"{STUDY}/stage4_eval_dpo_gc_only.yml",
        "done_file": OUT / "stage4_eval/dpo_gc_only_b0p05/complete.json",
        "deps": ["stage2_dpo_gc_only"],
        "train_summary": OUT / "stage2_dpo/dpo_gc_only_b0p05_train_summary.json",
        "env": {"POSTTRAIN_EVAL_TAG": "dpo_gc_only_b0p05"},
    },
    {
        "name": "stage4_eval_grpo_full",
        "script": "scripts/posttrain_completep/stage4_eval.py",
        "cfg": f"{STUDY}/stage4_eval_grpo_full.yml",
        "done_file": OUT / "stage4_eval/grpo_full_kl0p1/complete.json",
        "deps": ["stage3_grpo_full"],
        "train_summary": OUT / "stage3_grpo/grpo_full_kl0p1_train_summary.json",
        "env": {"POSTTRAIN_EVAL_TAG": "grpo_full_kl0p1"},
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="3,5,6,0,1,2,4,7")
    args = parser.parse_args()
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]

    LOG.mkdir(parents=True, exist_ok=True)
    lock = (LOG / "queue-vivace.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    by_name = {j["name"]: j for j in JOBS}
    running: dict[str, tuple[subprocess.Popen, int]] = {}
    failed: set[str] = set()
    assignments: dict[str, dict] = {}

    while True:
        # Poll running jobs
        for name in list(running):
            proc, gpu = running[name]
            rc = proc.poll()
            if rc is not None:
                running.pop(name)
                if rc != 0 and not by_name[name]["done_file"].exists():
                    failed.add(name)

        states = {}
        ready = []
        for j in JOBS:
            name = j["name"]
            if j["done_file"].exists():
                states[name] = "COMPLETE"
            elif name in running:
                states[name] = f"RUNNING_GPU{running[name][1]}"
            elif name in failed:
                states[name] = "FAILED"
            elif any(not by_name[d]["done_file"].exists() for d in j["deps"]):
                states[name] = "WAITING_DEPS"
            else:
                states[name] = "PENDING_IDLE_GPU"
                ready.append(j)

        if ready and not (LOG / "STOP").exists():
            for gpu in gpu_ids:
                if not ready:
                    break
                if not gpu_is_idle(gpu):
                    continue
                j = ready.pop(0)
                name = j["name"]
                env = os.environ.copy()
                env["POSTTRAIN_STUDY"] = STUDY
                env.update(j["env"])
                if "train_summary" in j:
                    ts = json.loads(j["train_summary"].read_text())
                    env["POSTTRAIN_EVAL_CKPT_DIR"] = str(ROOT / ts["checkpoint_dir"])
                    env["POSTTRAIN_EVAL_STEP"] = str(ts["checkpoint_step"])
                wlog = LOG / f"{name}-wrapper.log"
                with wlog.open("ab") as f:
                    proc = subprocess.Popen(
                        ["bash", "scripts/posttrain_completep/run_worker.sh", j["script"], j["cfg"], str(gpu), name],
                        cwd=str(ROOT),
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        close_fds=True,
                    )
                running[name] = (proc, gpu)
                assignments[name] = {
                    "pid": proc.pid,
                    "gpu": gpu,
                    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
                states[name] = f"LAUNCHED_GPU{gpu}"
                time.sleep(3)

        done = all(states[j["name"]] == "COMPLETE" for j in JOBS)
        write(
            OUT / "queue-vivace.json",
            {
                "study": STUDY,
                "gpus": gpu_ids,
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "pid": os.getpid(),
                "status": "ALL_COMPLETE" if done else "RUNNING",
                "jobs": states,
                "assignments": assignments,
            },
        )
        if done:
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
