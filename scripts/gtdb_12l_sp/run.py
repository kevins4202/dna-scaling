"""Native Standard-Parameterization (SP) 12L w512 (26.1M) @ 250M runner with strict reload verification."""
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import shutil
import signal
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/gtdb_completep"))
from initialization import initialize_hyena_skip_coefficients
import numpy as np
import torch
import wandb
import yaml
from savanna.arguments import GlobalConfig
from savanna.checkpointing import load_checkpoint, save_ds_checkpoint
from savanna.initialize import initialize_megatron
from savanna.profiler import EmptyProfiler
from savanna.utils import Timers
import savanna.training as training

spec = importlib.util.spec_from_file_location("gtdb_reference", ROOT / "scripts/gtdb_250m/run.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

STUDY = os.environ.get("SP12L_STUDY", "gtdb-12l-sp-w512-v1")
CELL = os.environ["SP12L_CELL"]
CASE = json.loads((ROOT / "reports" / STUDY / "cases.json").read_text())[CELL]
OUT = ROOT / "reports" / STUDY
LOG = ROOT / "logs" / STUDY
CKPT = ROOT / "checkpoints" / STUDY
DATA = ROOT / "data/gtdb-100m-v1"

sha = ref.sha
write = ref.write
read = ref.read
rows = ref.rows

TOTAL = int(CASE["steps"])
WARMUP = int(CASE["warmup_steps"])
QUICK = {0, WARMUP, *range(250, TOTAL, 250), TOTAL}
FULL = {max(1, TOTAL // 3), max(1, 2 * TOTAL // 3), TOTAL}
STOP = False


def scheduled_lr(step: int, peak: float) -> float:
    if step <= WARMUP:
        return peak * step / WARMUP
    return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - WARMUP) / (TOTAL - WARMUP))))


def main() -> None:
    global STOP
    mode = os.environ.get("SP12L_MODE", "train")
    assert mode in ["smoke", "smoke-verify", "train", "verify"]

    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    name = Path(c.save).name
    peak = float(c.lr)
    assert name == CELL and abs(peak - float(CASE["peak_lr"])) < 1e-12
    assert (not c.use_mup) and int(c.num_layers) == int(CASE["layers"]) and int(c.hidden_size) == int(CASE["width"])
    assert int(c.seq_length) == 4096 and int(c.gradient_accumulation_steps) == 8 and int(c.seed) == 6200
    assert c.to_upper is None and c.lowercase_loss_reweighting == 1.0 and abs(c.weight_decay - 0.1) < 1e-12

    tag = "smoke-" + name if mode.startswith("smoke") else name
    trial = OUT / tag
    trial.mkdir(parents=True, exist_ok=True)
    folder = CKPT / tag
    folder.mkdir(parents=True, exist_ok=True)
    c.save = str(folder)
    c.log_dir = str(LOG / tag)
    c.load = None

    initialize_megatron(global_config=c)
    torch.set_num_threads(4)

    # Zero-init uninitialized conv_bias D before FP32 masters are built (matches all our studies)
    orig_get_model = training.get_model
    def get_model_sp(global_config, use_cache=False):
        model = orig_get_model(global_config, use_cache=use_cache)
        skips = initialize_hyena_skip_coefficients(model)
        assert len(skips) == 8, len(skips)
        return model
    training.get_model = get_model_sp

    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        engine, optimizer, _ = training.setup_model_and_optimizer(global_config=c, use_cache=False, iteration=0)
    engine.lr_scheduler = None

    actual_count = sum(p.numel() for p in engine.module.parameters())
    assert actual_count == 26_094_880, actual_count

    end = 2 if mode.startswith("smoke") else TOTAL
    receipts = [read(f)["step"] for f in trial.glob("step*-checkpoint.json")]
    resume = max(receipts, default=0)

    if resume > 0:
        c.load = str(folder)
        c.iteration = resume
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            loaded = load_checkpoint(c, engine, optimizer, None, iteration=resume)
        assert loaded == resume, (loaded, resume)
        c.load = None
    else:
        write(
            trial / "initial.json",
            {
                "seed": c.seed,
                "parameter_count": actual_count,
                "parameter_buffer_sha256": ref.helpers.parameter_digest(engine.module),
                "fp32_masters_sha256": ref.master_digest(engine),
            },
        )

    for g in engine.optimizer.param_groups:
        g["lr"] = scheduled_lr(resume, peak)
    write(
        trial / "optimizer-groups.json",
        {
            "groups": [
                {"group": i, "weight_decay": g["weight_decay"], "eps": g["eps"], "elements": sum(p.numel() for p in g["params"])}
                for i, g in enumerate(engine.optimizer.param_groups)
            ],
            "parameterization": "native Savanna SP (use_mup=false)",
        },
    )

    runid = hashlib.sha256((STUDY + "/" + tag).encode()).hexdigest()[:16]
    run = wandb.init(
        entity="ksong_",
        project="dna-scaling",
        id=runid,
        name=f"{STUDY}-{tag}",
        group=STUDY,
        job_type="checkpoint-verification" if "verify" in mode else "smoke" if mode == "smoke" else "train",
        resume="allow",
        config={
            "parameterization": "native Savanna SP (use_mup=false)",
            "layers": int(CASE["layers"]),
            "width": int(CASE["width"]),
            "parameters": actual_count,
            "schedule": "cosine",
            "steps": end,
            "warmup_steps": WARMUP,
            "peak_lr": peak,
            "weight_decay": 0.1,
            "seed": c.seed,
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
    for pat in ["train/*", "eval/*", "perf/*"]:
        run.define_metric(pat, step_metric="tokens_seen")

    panels = {n: rows(DATA / (n + ".jsonl")) for n in ["validation", "validation-quick", "training-panel"]}
    if mode.startswith("smoke"):
        panels = {k: v[:2] for k, v in panels.items()}

    def eval_at(step: int, panel: str) -> dict:
        path = trial / f"eval-step{step}-{panel}.json"
        if path.exists():
            return read(path)["evaluation"]
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            result = ref.evaluate(engine, panels[panel])
        write(path, {"step": step, "processed_tokens": step * 32768, "panel": panel, "evaluation": result})
        metrics = {"tokens_seen": step * 32768, "optimizer_step": step}
        for key in ["ordinary_nll", "genome_macro_nll", "perplexity", "accuracy"]:
            metrics["eval/" + panel + "/" + key] = result[key]
        run.log(metrics)
        print("SP12L_EVAL", tag, step, panel, result["genome_macro_nll"], flush=True)
        return result

    def save_ckpt(step: int) -> None:
        c.iteration = step
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            save_ds_checkpoint(step, engine, c)
        files = list((folder / f"global_step{step}").glob("*.pt"))
        assert len(files) >= 2
        write(trial / f"step{step}-checkpoint.json", {"step": step, "files_sha256": {str(f.relative_to(ROOT)): sha(f) for f in files}})
        if mode == "train":
            all_ckpts = sorted((x for x in folder.glob("global_step*") if x.is_dir()), key=lambda x: int(x.name.replace("global_step", "")))
            keep = set(x.name for x in all_ckpts[-2:]) | {f"global_step{end}"}
            for x in all_ckpts:
                if x.name not in keep:
                    rec = trial / (x.name.replace("global_step", "step") + "-checkpoint.json")
                    if rec.exists():
                        rec.rename(rec.with_suffix(".retired.json"))
                    shutil.rmtree(x)

    if "verify" in mode:
        assert resume == end, (resume, end)
        expected = read(trial / f"eval-step{end}-validation.json")["evaluation"]
        before = ref.helpers.parameter_digest(engine.module)
        masters = ref.master_digest(engine)
        counters = ref.helpers.counters(engine)
        assert counters and min(counters) == max(counters) == end
        def forbid(*a, **kw):
            raise RuntimeError("No updates during verification")
        engine.step = forbid
        engine.optimizer.step = forbid
        actual = ref.evaluate(engine, panels["validation"])
        diffs = [abs(x["nll_sum"] / x["tokens"] - y["nll_sum"] / y["tokens"]) for x, y in zip(actual["records"], expected["records"])]
        assert len(actual["records"]) == len(expected["records"]) and max(diffs) < 1e-6
        assert ref.helpers.parameter_digest(engine.module) == before and ref.master_digest(engine) == masters
        write(trial / "verification.json", {"strict_reload": True, "max_window_nll_difference": max(diffs), "limit": 1e-6})
        write(
            trial / "complete.json",
            {
                "complete": True,
                "parameterization": "SP",
                "layers": int(CASE["layers"]),
                "width": int(CASE["width"]),
                "parameters": actual_count,
                "peak_lr": peak,
                "steps": end,
                "processed_tokens": end * 32768,
                "final_validation_nll": actual["genome_macro_nll"],
                "verification_sha256": sha(trial / "verification.json"),
            },
        )
        run.summary.update({"verified_complete": True, "final_validation_nll": actual["genome_macro_nll"]})
    else:
        assert not (trial / "complete.json").exists()
        if resume == 0:
            eval_at(0, "validation-quick")
            eval_at(0, "training-panel")
            if mode == "train":
                eval_at(0, "validation")

        data = np.memmap(ROOT / "data/gtdb-100m-v1/train-100m.bin", dtype=np.uint8, mode="r").reshape((-1, 4097))
        def batches():
            for sample in range(resume * 8, end * 8):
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
            for step in range(resume + 1, end + 1):
                c.iteration = step
                lr_now = scheduled_lr(step, peak)
                for g in engine.optimizer.param_groups:
                    g["lr"] = lr_now
                t0 = time.monotonic()
                with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
                    losses, skipped = training.train_step(c, timers, iterator, engine, optimizer, None, None, profiler)
                sec = time.monotonic() - t0
                loss = float(losses["lm_loss"])
                if skipped != 0 or not math.isfinite(loss):
                    write(trial / "numerical-failure.json", {"step": step, "loss": str(loss), "skipped": int(skipped)})
                    run.finish()
                    raise ArithmeticError("Nonfinite loss")
                grad = float(engine.get_global_grad_norm())
                event = {
                    "optimizer_step": step,
                    "tokens_seen": step * 32768,
                    "train/nll": loss,
                    "train/learning_rate": lr_now,
                    "train/gradient_norm": grad,
                    "perf/update_seconds": sec,
                    "perf/tokens_per_second": 32768.0 / sec,
                }
                history.write(json.dumps(event, allow_nan=False) + "\n")
                history.flush()
                run.log(event)
                if step % 25 == 0 or step <= resume + 3:
                    print("SP12L_TRAIN", tag, step, loss, lr_now, flush=True)
                if STOP or (LOG / "STOP").exists():
                    save_ckpt(step)
                    run.finish()
                    torch.distributed.destroy_process_group()
                    return
                if step in QUICK or step == end:
                    eval_at(step, "validation-quick")
                    eval_at(step, "training-panel")
                if step in FULL or step == end:
                    eval_at(step, "validation")
                if step % 250 == 0 or step in [WARMUP, end]:
                    save_ckpt(step)

    run.finish()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
