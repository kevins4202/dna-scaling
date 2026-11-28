"""500M-token 24L official-muP LR diagnostic runner (w256, 13.38M params) reusing verified step-0 checkpoint."""
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import signal
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/gtdb_24l_mup_2b"))
import adapter
import numpy as np
import torch
import wandb
import yaml
from savanna import mpu
from savanna.arguments import GlobalConfig
from savanna.checkpointing import check_checkpoint_args, load_checkpoint, save_ds_checkpoint
from savanna.initialize import initialize_megatron
from savanna.profiler import EmptyProfiler
from savanna.utils import Timers
import savanna.training as training

spec = importlib.util.spec_from_file_location("gtdb_reference", ROOT / "scripts/gtdb_250m/run.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

STUDY = "gtdb-24l-mup-500m-lr-v1"
CELL = os.environ["MUP_500M_CELL"]
OUT = ROOT / "reports" / STUDY
LOG = ROOT / "logs" / STUDY
CKPT = ROOT / "checkpoints" / STUDY
DATA = ROOT / "data/gtdb-100m-v1"
CASE = json.loads((OUT / "cases.json").read_text())[CELL]

sha = ref.sha
write = ref.write
read = ref.read
rows = ref.rows

WIDTH = int(CASE["width"])
TOTAL = int(CASE["steps"])
WARMUP = int(CASE["warmup_steps"])
QUICK = {0, WARMUP, *range(500, TOTAL, 500), TOTAL}
FULL = {max(1, TOTAL // 3), max(1, 2 * TOTAL // 3), TOTAL}
STOP = False


def scheduled(step: int, peak: float) -> float:
    return adapter.scheduled_base_lr(step, peak, total=TOTAL, warmup=WARMUP)


def restore_rng(client: dict) -> None:
    random.setstate(client["random_rng_state"])
    np.random.set_state(client["np_rng_state"])
    torch.set_rng_state(client["torch_rng_state"])
    torch.cuda.set_rng_state(client["cuda_rng_state"])
    mpu.get_cuda_rng_tracker().set_states(client["rng_tracker_states"])


def main() -> None:
    global STOP
    mode = os.environ.get("GTDB_MUP_MODE", "train")
    assert mode in ["train", "verify"]
    ch = sha(OUT / "cases.json")

    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    name = Path(c.save).name
    peak = c.lr
    assert name == CELL and abs(peak - float(CASE["base_peak_lr"])) < 1e-12
    assert c.use_mup and c.num_layers == 24 and c.hidden_size == WIDTH and c.seq_length == 4096
    assert c.gradient_accumulation_steps == 8 and c.weight_decay == 0.1 and c.seed == 6200

    trial = OUT / name
    trial.mkdir(parents=True, exist_ok=True)
    folder = CKPT / name
    folder.mkdir(parents=True, exist_ok=True)
    c.save = str(folder)
    c.log_dir = str(LOG / name)
    c.load = None

    initialize_megatron(global_config=c)
    torch.set_num_threads(4)
    template = read(ROOT / CASE["source_family_shapes"])
    manifest = []
    setup = adapter.install(template, lambda x: manifest.extend(x))
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        engine, optimizer, _ = setup(global_config=c, use_cache=False, iteration=0)
    engine.lr_scheduler = None

    actual_count = sum(p.numel() for p in engine.module.parameters())
    assert actual_count == 13380640, actual_count

    zero = read(ROOT / CASE["source_canonical_zero"])
    for f, h in zero["files_sha256"].items():
        assert sha(ROOT / f) == h, f

    receipts = []
    for f in trial.glob("step*-checkpoint.json"):
        d = read(f)
        assert d["cases_sha256"] == ch
        for n, h in d["files_sha256"].items():
            assert sha(ROOT / n) == h, n
        receipts.append(d["step"])
    resume = max(receipts, default=0)

    if resume > 0:
        c.load = str(folder)
        c.iteration = resume
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            loaded = load_checkpoint(c, engine, optimizer, None, iteration=resume)
        assert loaded == resume, (loaded, resume)
        c.load = None
    else:
        checkpoint_ret, client = engine.load_checkpoint(
            str(ROOT / zero["checkpoint_dir"]),
            tag="global_step0",
            load_optimizer_states=True,
            load_lr_scheduler_states=False,
            load_module_strict=True,
        )
        assert checkpoint_ret and client["iteration"] == 0 and engine.global_steps == 0
        check_checkpoint_args(global_config=c, checkpoint_args=client["args"])
        restore_rng(client)
        assert ref.helpers.parameter_digest(engine.module) == zero["parameter_buffer_sha256"]
        assert ref.master_digest(engine) == zero["fp32_masters_sha256"]

    adapter.apply_lr(engine.optimizer.param_groups, scheduled(resume, peak))
    expected_matrix_multiplier = 160.0 / WIDTH
    assert any(abs(g["mup_lr_multiplier"] - expected_matrix_multiplier) < 1e-12 for g in engine.optimizer.param_groups)
    assert all(
        any(abs(g["mup_lr_multiplier"] - m) < 1e-12 for m in [1.0, expected_matrix_multiplier])
        for g in engine.optimizer.param_groups
    )

    runid = hashlib.sha256((STUDY + "/" + name + "/" + ch).encode()).hexdigest()[:16]
    run = wandb.init(
        entity="ksong_",
        project="dna-scaling",
        id=runid,
        name="gtdb-24l-500m-lr-" + name,
        group=STUDY,
        job_type="verify" if mode == "verify" else "train",
        resume="allow",
        config={
            "training_config": yaml.safe_load((ROOT / "configs" / STUDY / f"{name}.yml").read_text()),
            "layers": 24,
            "width": WIDTH,
            "base_width": 160,
            "parameters": actual_count,
            "base_peak_lr": peak,
            "steps": TOTAL,
            "warmup_steps": WARMUP,
            "host": socket.gethostname(),
            "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        },
        settings=wandb.Settings(
            disable_code=True,
            disable_git=True,
            console="off",
            init_timeout=120,
            x_stats_gpu_device_ids=[int(os.environ["CUDA_VISIBLE_DEVICES"])],
        ),
    )
    run.define_metric("tokens_seen")
    run.define_metric("optimizer_step")
    for pat in ["train/*", "eval/*", "perf/*"]:
        run.define_metric(pat, step_metric="tokens_seen")

    panels = {n: rows(DATA / (n + ".jsonl")) for n in ["validation", "validation-quick", "training-panel"]}

    def eval_at(step: int, panel: str) -> dict:
        path = trial / f"eval-step{step}-{panel}.json"
        if path.exists():
            d = read(path)
            assert d["cases_sha256"] == ch
            return d["evaluation"]
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            result = ref.evaluate(engine, panels[panel])
        write(path, {"step": step, "processed_tokens": step * 32768, "panel": panel, "evaluation": result, "cases_sha256": ch})
        metrics = {"tokens_seen": step * 32768, "optimizer_step": step}
        for key in ["ordinary_nll", "genome_macro_nll", "perplexity", "accuracy"]:
            metrics["eval/" + panel + "/" + key] = result[key]
        run.log(metrics)
        print("MUP500MLR_EVAL", name, step, panel, result["ordinary_nll"], flush=True)
        return result

    def save_ckpt(step: int) -> None:
        c.iteration = step
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            save_ds_checkpoint(step, engine, c)
        files = list((folder / f"global_step{step}").glob("*.pt"))
        assert len(files) >= 2
        write(
            trial / f"step{step}-checkpoint.json",
            {"step": step, "cases_sha256": ch, "files_sha256": {str(f.relative_to(ROOT)): sha(f) for f in files}},
        )
        all_ckpts = sorted(
            (x for x in folder.glob("global_step*") if x.is_dir()),
            key=lambda x: int(x.name.replace("global_step", "")),
        )
        keep = set(x.name for x in all_ckpts[-2:]) | {f"global_step{TOTAL}"}
        for x in all_ckpts:
            if x.name in keep:
                continue
            receipt = trial / (x.name.replace("global_step", "step") + "-checkpoint.json")
            if receipt.exists():
                receipt.rename(receipt.with_suffix(".retired.json"))
            shutil.rmtree(x)

    if mode == "verify":
        assert resume == TOTAL, (resume, TOTAL)
        expected = read(trial / f"eval-step{TOTAL}-validation.json")["evaluation"]
        before = ref.helpers.parameter_digest(engine.module)
        masters = ref.master_digest(engine)
        counters = ref.helpers.counters(engine)
        assert counters and min(counters) == max(counters) == TOTAL

        def forbid(*a, **kw):
            raise RuntimeError("No optimizer updates during verification")

        engine.step = forbid
        engine.optimizer.step = forbid
        actual = ref.evaluate(engine, panels["validation"])
        diffs = [
            abs(x["nll_sum"] / x["tokens"] - y["nll_sum"] / y["tokens"])
            for x, y in zip(actual["records"], expected["records"])
        ]
        assert len(actual["records"]) == len(expected["records"]) and max(diffs) < 1e-6
        assert ref.helpers.parameter_digest(engine.module) == before
        assert ref.master_digest(engine) == masters
        assert ref.helpers.counters(engine) == counters
        write(
            trial / "verification.json",
            {"strict_reload": True, "max_window_nll_difference": max(diffs), "limit": 1e-6, "cases_sha256": ch},
        )
        write(
            trial / "complete.json",
            {
                "complete": True,
                "layers": 24,
                "width": WIDTH,
                "parameters": actual_count,
                "base_peak_lr": peak,
                "schedule": "cosine",
                "steps": TOTAL,
                "processed_tokens": TOTAL * 32768,
                "final_validation_ordinary_nll": actual["ordinary_nll"],
                "final_validation_nll": actual["genome_macro_nll"],
                "verification_sha256": sha(trial / "verification.json"),
                "cases_sha256": ch,
            },
        )
        run.summary.update({"verified_complete": True, "final_validation_ordinary_nll": actual["ordinary_nll"]})
    else:
        assert not (trial / "complete.json").exists()
        if resume == 0:
            eval_at(0, "validation-quick")
            eval_at(0, "training-panel")

        data = np.memmap(ROOT / "data/gtdb-100m-v1/train-100m.bin", dtype=np.uint8, mode="r").reshape((-1, 4097))
        assert TOTAL * 8 <= len(data)

        def batches():
            for sample in range(resume * 8, TOTAL * 8):
                yield {"text": torch.from_numpy(np.array(data[sample], dtype=np.int64))[None, :]}

        iterator = batches()
        timers = Timers(use_wandb=False, tensorboard_writer=None)
        profiler = EmptyProfiler()

        def stop_signal(*args):
            global STOP
            STOP = True

        signal.signal(signal.SIGTERM, stop_signal)
        signal.signal(signal.SIGINT, stop_signal)

        with (trial / "training.jsonl").open("a") as history:
            for step in range(resume + 1, TOTAL + 1):
                c.iteration = step
                base_lr = scheduled(step, peak)
                adapter.apply_lr(engine.optimizer.param_groups, base_lr)
                start_t = time.monotonic()
                with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
                    losses, skipped = training.train_step(c, timers, iterator, engine, optimizer, None, None, profiler)
                seconds = time.monotonic() - start_t
                loss = float(losses["lm_loss"])
                if skipped != 0 or not math.isfinite(loss):
                    write(trial / "numerical-failure.json", {"step": step, "loss": str(loss), "skipped": int(skipped)})
                    raise ArithmeticError("Nonfinite loss or skipped update")
                grad = float(engine.get_global_grad_norm())
                if not math.isfinite(grad):
                    write(trial / "numerical-failure.json", {"step": step, "gradient_norm": str(grad)})
                    raise ArithmeticError("Nonfinite gradient")
                event = {
                    "optimizer_step": step,
                    "tokens_seen": step * 32768,
                    "train/nll": loss,
                    "train/base_learning_rate": base_lr,
                    "train/gradient_norm": grad,
                    "perf/update_seconds": seconds,
                }
                history.write(json.dumps(event, allow_nan=False) + "\n")
                history.flush()
                run.log(event)
                if step % 100 == 0 or step <= resume + 2:
                    print("MUP500MLR_TRAIN", name, step, loss, base_lr, flush=True)
                if STOP or (ROOT / "logs" / STUDY / "STOP").exists():
                    save_ckpt(step)
                    run.finish()
                    torch.distributed.destroy_process_group()
                    return
                if step in QUICK or step == TOTAL:
                    eval_at(step, "validation-quick")
                    eval_at(step, "training-panel")
                if step in FULL or step == TOTAL:
                    eval_at(step, "validation")
                if step % 500 == 0 or step == TOTAL:
                    save_ckpt(step)

    run.finish()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
