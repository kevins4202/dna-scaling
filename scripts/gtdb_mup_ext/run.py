"""Registered official muP extension runner: 2B cosine anchors (w224/w512) + w768 (58M) WSD trunk & cooldown branches."""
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
sys.path.insert(0, str(Path(__file__).parent))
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

STUDY = "gtdb-official-mup-ext-v1"
WIDTH = int(os.environ["MUP_EXT_WIDTH"])
assert WIDTH in [224, 512, 768]
CELL = os.environ["MUP_EXT_CELL"]
CASE = json.loads((ROOT / "reports" / STUDY / "cases.json").read_text())[CELL]
OUT = ROOT / "reports" / STUDY / f"w{WIDTH}"
LOG = ROOT / "logs" / STUDY / f"w{WIDTH}"
CKPT = ROOT / "checkpoints" / STUDY / f"w{WIDTH}"
DATA = ROOT / "data/gtdb-100m-v1"

sha = ref.sha
write = ref.write
read = ref.read
rows = ref.rows

SCHEDULE = CASE["schedule"]  # 'cosine', 'wsd_trunk', 'wsd_decay'
START_STEP = int(CASE["start_step"])
TOTAL = int(CASE["steps"])
WARMUP = int(CASE["warmup_steps"])
PRESERVED_STEPS = set(CASE.get("branch_checkpoints", []))

EXPECTED_COUNTS = {
    224: 5_223_358,
    512: 26_094_880,
    768: 58_016_688,
}

if SCHEDULE == "wsd_decay":
    QUICK = {START_STEP, *range(((START_STEP // 250) + 1) * 250, TOTAL, 250), TOTAL}
    span = TOTAL - START_STEP
    FULL = {TOTAL} if span <= 2000 else {START_STEP + span // 2, TOTAL}
elif SCHEDULE == "wsd_trunk":
    QUICK = {0, WARMUP, *range(250, TOTAL, 250), *PRESERVED_STEPS, TOTAL}
    FULL = {max(1, TOTAL // 3), max(1, 2 * TOTAL // 3), TOTAL}
else:
    QUICK = {0, WARMUP, *range(250, TOTAL, 250), TOTAL}
    FULL = {max(1, TOTAL // 3), max(1, 2 * TOTAL // 3), TOTAL}


def scheduled(step: int, peak: float) -> float:
    if SCHEDULE == "cosine":
        return adapter.scheduled_base_lr(step, peak, total=TOTAL, warmup=WARMUP)
    if SCHEDULE == "wsd_trunk":
        assert 0 <= step <= TOTAL
        if step <= WARMUP:
            return peak * step / WARMUP
        return peak
    if SCHEDULE == "wsd_decay":
        assert START_STEP <= step <= TOTAL
        if step <= START_STEP:
            return peak
        progress = (step - START_STEP) / (TOTAL - START_STEP)
        return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
    raise ValueError(f"Unknown schedule: {SCHEDULE}")


STOP = False


def restore_rng(client: dict) -> None:
    random.setstate(client["random_rng_state"])
    np.random.set_state(client["np_rng_state"])
    torch.set_rng_state(client["torch_rng_state"])
    torch.cuda.set_rng_state(client["cuda_rng_state"])
    mpu.get_cuda_rng_tracker().set_states(client["rng_tracker_states"])


def guard() -> dict:
    p = read(OUT / "protocol.json")
    assert sha(OUT / "family-shapes.json") == p["family_sha256"]
    for name, h in p["files_sha256"].items():
        assert sha(ROOT / name) == h, name
    return p


def audit_initialization(model, engine, family: dict, width: int) -> dict:
    """Strict empirical audit confirming official muP initialization & Hyena skip zeroing."""
    modules = dict(model.named_modules())
    width_mult = width / 224.0
    matrix_checks = []
    emb_checks = []
    for name, spec in family["gaussian_initializers"].items():
        w = modules[name].weight.detach().float()
        assert torch.isfinite(w).all(), f"Nonfinite weight at init: {name}"
        emp_std = float(w.std().item())
        ninf = modules[name].weight.infshape.ninf()
        if ninf == 2:
            # Official mup.init.normal_ divides std by sqrt(fan_in_mult) = sqrt(width_mult)
            expected_std = spec["std"] / math.sqrt(width_mult)
            ratio = emp_std / expected_std
            assert 0.85 <= ratio <= 1.15, (name, emp_std, expected_std, ratio)
            matrix_checks.append({"name": name, "emp_std": emp_std, "expected_std": expected_std, "ratio": ratio})
        else:
            expected_std = spec["std"]
            ratio = emp_std / expected_std
            assert 0.85 <= ratio <= 1.15, (name, emp_std, expected_std, ratio)
            emb_checks.append({"name": name, "emp_std": emp_std, "expected_std": expected_std, "ratio": ratio})

    # Verify all 8 Hyena skip coefficients D (conv_bias) are strictly 0.0
    hyena_skips = []
    for name, mod in model.named_modules():
        if mod.__class__.__name__ == "ParallelHyenaOperator":
            max_abs = float(mod.conv_bias.detach().float().abs().max().item())
            assert max_abs == 0.0, (name, max_abs)
            hyena_skips.append({"name": name + ".conv_bias", "max_abs": max_abs})
    assert len(hyena_skips) == 8, len(hyena_skips)

    # Verify MuSharedReadout weight tying
    emb_w = model.sequential[0].word_embeddings.weight
    readout = model.sequential[-1]
    assert readout.__class__.__name__ == "MuSharedReadout"
    assert readout.weight is emb_w
    assert abs(emb_w.infshape.width_mult() - width_mult) < 1e-12

    # Verify FA2 softmax scale = 1/32
    attn_scales = []
    for name, mod in model.named_modules():
        if getattr(mod, "use_flash_attention_v2", False):
            assert mod.hidden_size_per_attention_head == 32
            assert mod.norm_factor == 32.0
            assert abs(mod.attn.softmax_scale - 1.0 / 32.0) < 1e-12
            attn_scales.append({"name": name, "softmax_scale": mod.attn.softmax_scale, "norm_factor": mod.norm_factor})
    assert len(attn_scales) == 1

    # Verify official MuAdam LR/WD group scaling
    expected_lr_mult = 224.0 / width
    expected_hidden_wd = 0.1 * (width / 224.0)
    hidden_groups = [g for g in engine.optimizer.param_groups if abs(g["mup_lr_multiplier"] - expected_lr_mult) < 1e-12]
    assert hidden_groups, "Missing hidden-matrix muP optimizer group"
    for g in hidden_groups:
        assert abs(g["weight_decay"] - expected_hidden_wd) < 1e-12, (g["weight_decay"], expected_hidden_wd)

    return {
        "width": width,
        "base_width": 224,
        "width_mult": width_mult,
        "hidden_matrix_lr_mult": expected_lr_mult,
        "hidden_matrix_wd": expected_hidden_wd,
        "n_matrix_gaussian_checked": len(matrix_checks),
        "matrix_std_ratio_min_max": [
            min(x["ratio"] for x in matrix_checks),
            max(x["ratio"] for x in matrix_checks),
        ],
        "n_nonmatrix_gaussian_checked": len(emb_checks),
        "hyena_skip_zero_count": len(hyena_skips),
        "shared_readout_tied": True,
        "attention_scales": attn_scales,
        "status": "INIT_AUDIT_PASSED",
    }


def main() -> None:
    global STOP
    mode = os.environ.get("GTDB_MUP_MODE", "train")
    protocol = guard()
    ph = sha(OUT / "protocol.json")
    assert protocol["launch_allowed"]
    assert mode in ["capture", "smoke", "smoke-verify", "train", "verify"]

    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    name = Path(c.save).name
    peak = c.lr
    assert peak == 0.003 and name == CELL
    assert protocol["cases"][name]["width"] == WIDTH and protocol["cases"][name]["steps"] == TOTAL
    assert c.use_mup and c.num_layers == 12 and c.seq_length == 4096 and c.gradient_accumulation_steps == 8
    assert c.to_upper is None and c.lowercase_loss_reweighting == 1.0 and c.weight_decay == 0.1
    assert c.hidden_size == WIDTH and c.seed == 6200

    tag = "smoke-recipe33-" + name if mode.startswith("smoke") else name
    trial = OUT / tag
    trial.mkdir(parents=True, exist_ok=True)
    folder = CKPT / tag
    folder.mkdir(parents=True, exist_ok=True)
    c.save = str(folder)
    c.log_dir = str(LOG / tag)
    c.load = None

    initialize_megatron(global_config=c)
    torch.set_num_threads(4)
    template = read(OUT / "family-shapes.json")
    manifest = []
    setup = adapter.install(template, lambda x: manifest.extend(x))
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        engine, optimizer, _ = setup(global_config=c, use_cache=False, iteration=0)
    engine.lr_scheduler = None

    actual_count = sum(p.numel() for p in engine.module.parameters())
    assert actual_count == EXPECTED_COUNTS[WIDTH], (WIDTH, actual_count, EXPECTED_COUNTS[WIDTH])
    assert all("mup_lr_multiplier" in g for g in engine.optimizer.param_groups)
    write(
        trial / "mup-parameters.json",
        {"width": c.hidden_size, "base_width": 224, "parameter_count": actual_count, "parameters": manifest, "protocol_sha256": ph},
    )

    if mode == "capture":
        assert not (OUT / "canonical-zero.json").exists()
        init_audit = audit_initialization(engine.module, engine, template, WIDTH)
        init_audit["protocol_sha256"] = ph
        write(OUT / "init-audit.json", init_audit)
        zfolder = CKPT / "canonical-zero"
        assert not zfolder.exists()
        c.save = str(zfolder)
        save_ds_checkpoint(0, engine, c)
        files = list((zfolder / "global_step0").glob("*.pt"))
        assert len(files) >= 2
        write(
            OUT / "canonical-zero.json",
            {
                "optimizer_updates": 0,
                "parameter_count": actual_count,
                "parameter_buffer_sha256": ref.helpers.parameter_digest(engine.module),
                "fp32_masters_sha256": ref.master_digest(engine),
                "checkpoint_dir": str(zfolder.relative_to(ROOT)),
                "files_sha256": {str(f.relative_to(ROOT)): sha(f) for f in files},
                "init_audit_sha256": sha(OUT / "init-audit.json"),
                "protocol_sha256": ph,
            },
        )
        torch.distributed.destroy_process_group()
        return

    # Always verify canonical-zero integrity first
    zero = read(OUT / "canonical-zero.json")
    assert zero["protocol_sha256"] == ph
    if protocol["zero_sources"].get(str(WIDTH)):
        source_zero = read(ROOT / protocol["zero_sources"][str(WIDTH)])
        for key in ["parameter_buffer_sha256", "fp32_masters_sha256", "files_sha256", "checkpoint_dir"]:
            assert zero[key] == source_zero[key], key
    for f, h in zero["files_sha256"].items():
        assert sha(ROOT / f) == h, f

    end = 2 if mode.startswith("smoke") else TOTAL
    receipts = []
    for f in trial.glob("step*-checkpoint.json"):
        d = read(f)
        assert d["protocol_sha256"] == ph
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
    elif SCHEDULE == "wsd_decay" and not mode.startswith("smoke"):
        trunk_name = CASE["trunk_cell"]
        trunk_receipt = OUT / trunk_name / f"step{START_STEP}-checkpoint.json"
        assert trunk_receipt.exists(), f"Missing trunk branch checkpoint receipt: {trunk_receipt}"
        td = read(trunk_receipt)
        assert td["protocol_sha256"] == ph and td["step"] == START_STEP
        for n, h in td["files_sha256"].items():
            assert sha(ROOT / n) == h, n
        c.load = str(CKPT / trunk_name)
        c.iteration = START_STEP
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            loaded = load_checkpoint(c, engine, optimizer, None, iteration=START_STEP)
        assert loaded == START_STEP, (loaded, START_STEP)
        counters = ref.helpers.counters(engine)
        assert counters and min(counters) == max(counters) == START_STEP, counters
        c.load = None
        resume = START_STEP
        write(
            trial / "branch-source.json",
            {
                "trunk_cell": trunk_name,
                "start_step": START_STEP,
                "end_step": TOTAL,
                "trunk_receipt_sha256": sha(trunk_receipt),
                "parameter_buffer_sha256": ref.helpers.parameter_digest(engine.module),
                "fp32_masters_sha256": ref.master_digest(engine),
                "protocol_sha256": ph,
            },
        )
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
        write(
            trial / "initial.json",
            {
                "seed": c.seed,
                "parameter_count": actual_count,
                "parameter_buffer_sha256": ref.helpers.parameter_digest(engine.module),
                "fp32_masters_sha256": ref.master_digest(engine),
                "protocol_sha256": ph,
            },
        )

    adapter.apply_lr(engine.optimizer.param_groups, scheduled(resume, peak))
    group_manifest = [
        {
            "group": i,
            "lr_multiplier": g["mup_lr_multiplier"],
            "weight_decay": g["weight_decay"],
            "parameter_elements": sum(p.numel() for p in g["params"]),
        }
        for i, g in enumerate(engine.optimizer.param_groups)
    ]
    expected_matrix_multiplier = 224.0 / WIDTH
    assert any(abs(g["mup_lr_multiplier"] - expected_matrix_multiplier) < 1e-12 for g in engine.optimizer.param_groups)
    assert all(
        any(abs(g["mup_lr_multiplier"] - m) < 1e-12 for m in [1.0, expected_matrix_multiplier])
        for g in engine.optimizer.param_groups
    )
    write(
        trial / "optimizer-groups.json",
        {
            "groups": group_manifest,
            "base_weight_decay": 0.1,
            "optimizer": "DeepSpeed FusedAdam adam_w_mode=True; official mup.MuAdam with FusedAdam backend",
            "protocol_sha256": ph,
        },
    )

    runid = hashlib.sha256((STUDY + "/" + str(WIDTH) + "/" + tag + "/" + ph).encode()).hexdigest()[:16]
    run = wandb.init(
        entity="ksong_",
        project="dna-scaling",
        id=runid,
        name="gtdb-mup-" + tag,
        group=STUDY,
        job_type="checkpoint-verification" if "verify" in mode else "smoke" if mode == "smoke" else "train",
        resume="allow",
        config={
            "training_config": yaml.safe_load((ROOT / "configs" / STUDY / f"{name}.yml").read_text()),
            "parameterization": "official mup APIs with native Hyena integration",
            "protocol_sha256": ph,
            "layers": 12,
            "width": c.hidden_size,
            "base_width": 224,
            "parameters": actual_count,
            "schedule": SCHEDULE,
            "start_step": START_STEP,
            "steps": end,
            "warmup_steps": WARMUP,
            "base_peak_lr": peak,
            "base_weight_decay": 0.1,
            "seed": c.seed,
            "context_bases": 4096,
            "global_batch_targets": 32768,
            "host": socket.gethostname(),
            "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "nominal_training_targets": CASE["nominal_targets"],
            "actual_training_targets": TOTAL * 32768,
            "native_group_scaling": group_manifest,
        },
        settings=wandb.Settings(
            disable_code=True,
            disable_git=True,
            console="off",
            init_timeout=120,
            x_stats_gpu_device_ids=[int(os.environ["CUDA_VISIBLE_DEVICES"])],
        ),
    )
    write(trial / "wandb.json", {"id": run.id, "url": run.url, "protocol_sha256": ph})
    run.define_metric("tokens_seen")
    run.define_metric("optimizer_step")
    for pat in ["train/*", "eval/*", "perf/*", "mup/*"]:
        run.define_metric(pat, step_metric="tokens_seen")

    panels = {n: rows(DATA / (n + ".jsonl")) for n in ["validation", "validation-quick", "training-panel"]}
    if mode.startswith("smoke"):
        panels = {k: v[:2] for k, v in panels.items()}

    def eval_at(step: int, panel: str) -> dict:
        path = trial / f"eval-step{step}-{panel}.json"
        if path.exists():
            d = read(path)
            assert d["protocol_sha256"] == ph
            return d["evaluation"]
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            result = ref.evaluate(engine, panels[panel])
        write(path, {"step": step, "processed_tokens": step * 32768, "panel": panel, "evaluation": result, "protocol_sha256": ph})
        metrics = {"tokens_seen": step * 32768, "optimizer_step": step}
        for key in ["ordinary_nll", "genome_macro_nll", "perplexity", "accuracy", "genomes", "tokens"]:
            metrics["eval/" + panel + "/" + key] = result[key]
        run.log(metrics)
        print("MUP_EVAL", tag, step, panel, result["genome_macro_nll"], flush=True)
        return result

    def save_ckpt(step: int) -> None:
        c.iteration = step
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            save_ds_checkpoint(step, engine, c)
        files = list((folder / f"global_step{step}").glob("*.pt"))
        assert len(files) >= 2
        write(
            trial / f"step{step}-checkpoint.json",
            {"step": step, "protocol_sha256": ph, "files_sha256": {str(f.relative_to(ROOT)): sha(f) for f in files}},
        )
        if mode == "train":
            # Prune rolling checkpoints beyond last 2, NEVER deleting preserved WSD branch points or final endpoint.
            all_ckpts = sorted(
                (x for x in folder.glob("global_step*") if x.is_dir()),
                key=lambda x: int(x.name.replace("global_step", "")),
            )
            keep_recent = set(x.name for x in all_ckpts[-2:])
            keep_perm = {f"global_step{s}" for s in PRESERVED_STEPS | {end}}
            for x in all_ckpts:
                if x.name in keep_recent or x.name in keep_perm:
                    continue
                receipt = trial / (x.name.replace("global_step", "step") + "-checkpoint.json")
                if receipt.exists():
                    receipt.rename(receipt.with_suffix(".retired.json"))
                shutil.rmtree(x)

    if "verify" in mode:
        assert resume == end, (resume, end)
        expected = read(trial / f"eval-step{end}-validation.json")["evaluation"]
        before = ref.helpers.parameter_digest(engine.module)
        masters = ref.master_digest(engine)
        counters = ref.helpers.counters(engine)
        assert counters and min(counters) == max(counters) == end, (counters, end)

        def forbid(*a, **kw):
            raise RuntimeError("No optimizer updates during verification")

        engine.step = forbid
        engine.optimizer.step = forbid
        actual = ref.evaluate(engine, panels["validation"])
        diffs = []
        for x, y in zip(actual["records"], expected["records"]):
            assert x["id"] == y["id"] and x["tokens"] == y["tokens"]
            diffs.append(abs(x["nll_sum"] / x["tokens"] - y["nll_sum"] / y["tokens"]))
        assert len(actual["records"]) == len(expected["records"]) and max(diffs) < 1e-6
        assert ref.helpers.parameter_digest(engine.module) == before
        assert ref.master_digest(engine) == masters
        assert ref.helpers.counters(engine) == counters
        write(
            trial / "verification.json",
            {
                "strict_reload": True,
                "native_optimizer_layout": True,
                "parameter_and_master_unchanged": True,
                "max_window_nll_difference": max(diffs),
                "limit": 1e-6,
                "protocol_sha256": ph,
            },
        )
        write(
            trial / "complete.json",
            {
                "complete": True,
                "schedule": SCHEDULE,
                "start_step": START_STEP,
                "steps": end,
                "processed_tokens": end * 32768,
                "final_validation_nll": actual["genome_macro_nll"],
                "verification_sha256": sha(trial / "verification.json"),
                "protocol_sha256": ph,
            },
        )
        run.summary.update(
            {
                "verified_complete": True,
                "final_validation_nll": actual["genome_macro_nll"],
                "training_status": "verified_complete",
            }
        )
    else:
        assert not (trial / "complete.json").exists()
        if resume > START_STEP:
            old = trial / "training.jsonl"
            if old.exists():
                history = rows(old)
                tail = [r for r in history if r["optimizer_step"] > resume]
                if tail:
                    archive = trial / f"uncheckpointed-before-resume-{time.time_ns()}.jsonl"
                    archive.write_text("".join(json.dumps(r) + "\n" for r in tail))
                    old.write_text("".join(json.dumps(r) + "\n" for r in history if r["optimizer_step"] <= resume))

        if resume == START_STEP:
            eval_at(START_STEP, "validation-quick")
            eval_at(START_STEP, "training-panel")
            if mode == "train" and START_STEP == 0:
                eval_at(0, "validation")

        if mode == "smoke":
            captured = {}
            norm_module = dict(engine.module.named_modules())["sequential.15"]
            handle = norm_module.register_forward_hook(lambda module, args, out: captured.update(norm=out.detach()))
            text = panels["validation-quick"][0]["text"]
            raw = torch.tensor([list(text.encode("ascii")) + [1] * (4097 - len(text))], device="cuda")
            with torch.no_grad():
                actual = engine.module((raw[:, :-1], torch.arange(4096, device="cuda")[None, :], None))
                actual = actual[0] if isinstance(actual, (tuple, list)) else actual
                embedding = dict(engine.module.named_parameters())["sequential.0.word_embeddings.weight"]
                expected = torch.nn.functional.linear(captured["norm"] / embedding.infshape.width_mult(), embedding)
                maximum = float((actual.float() - expected.float()).abs().max())
                assert maximum < 1e-6, maximum
            handle.remove()
            write(
                trial / "forward-contract.json",
                {
                    "tied_readout_max_abs_difference": maximum,
                    "limit": 1e-6,
                    "attention_softmax_scale": 1.0 / 32.0,
                    "width": c.hidden_size,
                    "width_mult": c.hidden_size / 224.0,
                    "protocol_sha256": ph,
                },
            )

        data = np.memmap(ROOT / "data/gtdb-100m-v1/train-100m.bin", dtype=np.uint8, mode="r").reshape((-1, 4097))
        assert end * 8 <= len(data), (end * 8, len(data))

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
                base_lr = scheduled(step, peak)
                adapter.apply_lr(engine.optimizer.param_groups, base_lr)
                start_t = time.monotonic()
                with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
                    losses, skipped = training.train_step(c, timers, iterator, engine, optimizer, None, None, profiler)
                seconds = time.monotonic() - start_t
                loss = float(losses["lm_loss"])
                if skipped != 0 or not math.isfinite(loss):
                    write(
                        trial / "numerical-failure.json",
                        {
                            "step": step,
                            "loss": str(loss),
                            "skipped": int(skipped),
                            "base_lr": base_lr,
                            "protocol_sha256": ph,
                            "status": "nonfinite_or_skipped_update",
                        },
                    )
                    run.summary["training_status"] = "numerical_failure"
                    run.finish()
                    raise ArithmeticError("Nonfinite loss or skipped optimizer update")
                assert all(abs(g["lr"] - base_lr * g["mup_lr_multiplier"]) < 1e-15 for g in engine.optimizer.param_groups)
                grad = float(engine.get_global_grad_norm())
                if not math.isfinite(grad):
                    write(
                        trial / "numerical-failure.json",
                        {
                            "step": step,
                            "gradient_norm": str(grad),
                            "base_lr": base_lr,
                            "protocol_sha256": ph,
                            "status": "nonfinite_gradient",
                        },
                    )
                    run.summary["training_status"] = "numerical_failure"
                    run.finish()
                    raise ArithmeticError("Nonfinite gradient")
                event = {
                    "optimizer_step": step,
                    "tokens_seen": step * 32768,
                    "train/nll": loss,
                    "train/base_learning_rate": base_lr,
                    "train/gradient_norm": grad,
                    "perf/update_seconds": seconds,
                    "perf/tokens_per_second": 32768.0 / seconds,
                    "perf/gpu_memory_allocated_bytes": torch.cuda.memory_allocated(),
                }
                for i, g in enumerate(engine.optimizer.param_groups):
                    event[f"mup/group{i}_lr"] = g["lr"]
                    event[f"mup/group{i}_weight_decay"] = g["weight_decay"]
                history.write(json.dumps(event, allow_nan=False) + "\n")
                history.flush()
                run.log(event)
                if step % 25 == 0 or step <= resume + 3:
                    print("MUP_TRAIN", tag, step, loss, base_lr, flush=True)
                if STOP or (ROOT / "logs" / STUDY / "STOP").exists() or (trial / "STOP").exists():
                    save_ckpt(step)
                    write(trial / "paused.json", {"step": step, "fresh_native_checkpoint": True, "protocol_sha256": ph})
                    run.summary["training_status"] = "paused_with_checkpoint"
                    run.finish()
                    torch.distributed.destroy_process_group()
                    return
                if step in QUICK or step == end:
                    eval_at(step, "validation-quick")
                    eval_at(step, "training-panel")
                if step in FULL or step == end:
                    eval_at(step, "validation")
                if step % 250 == 0 or step in [WARMUP, end] or step in PRESERVED_STEPS:
                    save_ckpt(step)

        run.summary.update(
            {
                "training_finished": True,
                "final_optimizer_step": end,
                "final_tokens_seen": end * 32768,
                "training_status": "awaiting_reload_verification",
            }
        )

    run.finish()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
