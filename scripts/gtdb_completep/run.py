"""Registered CompleteP (alpha=1) + Bucket-1 Hyena-Filter runner for 12L & 24L StripedHyena-2."""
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

STUDY = os.environ["COMPLETEP_STUDY"]
CELL = os.environ["COMPLETEP_CELL"]
CASE = json.loads((ROOT / "reports" / STUDY / "cases.json").read_text())[CELL]
LAYERS = int(CASE["layers"])
WIDTH = int(CASE["width"])
LW = f"L{LAYERS}-w{WIDTH}"
OUT = ROOT / "reports" / STUDY / LW
LOG = ROOT / "logs" / STUDY / LW
CKPT = ROOT / "checkpoints" / STUDY / LW
DATA = ROOT / "data/gtdb-100m-v1"

sha = ref.sha
write = ref.write
read = ref.read
rows = ref.rows

TOTAL = int(CASE["steps"])
WARMUP = int(CASE["warmup_steps"])
QUICK = {0, WARMUP, *range(250, TOTAL, 250), TOTAL}
FULL = {max(1, TOTAL // 3), max(1, 2 * TOTAL // 3), TOTAL}


def scheduled(step: int, peak: float) -> float:
    return adapter.scheduled_base_lr(step, peak, total=TOTAL, warmup=WARMUP)


STOP = False


def restore_rng(client: dict) -> None:
    random.setstate(client["random_rng_state"])
    np.random.set_state(client["np_rng_state"])
    torch.set_rng_state(client["torch_rng_state"])
    torch.cuda.set_rng_state(client["cuda_rng_state"])
    mpu.get_cuda_rng_tracker().set_states(client["rng_tracker_states"])


def guard() -> dict:
    p = read(OUT / "protocol.json")
    assert sha(OUT / f"family-shapes-L{LAYERS}.json") == p["family_sha256"][str(LAYERS)]
    for name, h in p["files_sha256"].items():
        assert sha(ROOT / name) == h, name
    return p


def main() -> None:
    global STOP
    mode = os.environ.get("GTDB_COMPLETEP_MODE", "train")
    protocol = guard()
    ph = sha(OUT / "protocol.json")
    assert protocol["launch_allowed"]
    assert mode in ["smoke", "smoke-verify", "train", "verify"]

    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    name = Path(c.save).name
    peak = float(c.lr)
    assert name == CELL and abs(peak - float(CASE["base_peak_lr"])) < 1e-12
    assert int(protocol["cases"][name]["layers"]) == LAYERS
    assert int(protocol["cases"][name]["width"]) == WIDTH
    assert int(protocol["cases"][name]["steps"]) == TOTAL
    assert c.use_mup and int(c.num_layers) == LAYERS and int(c.seq_length) == 4096 and int(c.gradient_accumulation_steps) == 8
    assert c.to_upper is None and c.lowercase_loss_reweighting == 1.0 and abs(c.weight_decay - 0.1) < 1e-12
    assert int(c.hidden_size) == WIDTH and int(c.seed) == 6200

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
    template = read(OUT / f"family-shapes-L{LAYERS}.json")
    manifest = []
    setup = adapter.install(template, lambda x: manifest.extend(x))
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        engine, optimizer, _ = setup(global_config=c, use_cache=False, iteration=0)
    engine.lr_scheduler = None

    actual_count = sum(p.numel() for p in engine.module.parameters())
    expected_count = int(protocol["parameter_counts"][LW])
    assert actual_count == expected_count, (actual_count, expected_count)
    assert all("mup_lr_multiplier" in g for g in engine.optimizer.param_groups)
    write(
        trial / "completep-parameters.json",
        {
            "layers": LAYERS,
            "width": WIDTH,
            "base_layers": adapter.BASE_LAYERS,
            "base_width": adapter.BASE_WIDTH,
            "depth_alpha": adapter.DEPTH_ALPHA,
            "m_L": LAYERS / float(adapter.BASE_LAYERS),
            "m_d": WIDTH / float(adapter.BASE_WIDTH),
            "parameter_count": actual_count,
            "parameters": manifest,
            "protocol_sha256": ph,
        },
    )

    zero = read(OUT / "canonical-zero.json")
    assert zero["protocol_sha256"] == ph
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
    m_d = WIDTH / float(adapter.BASE_WIDTH)
    m_L = LAYERS / float(adapter.BASE_LAYERS)
    base_eps = float(c.optimizer["params"]["eps"])
    group_manifest = [
        {
            "group": i,
            "name": g["name"],
            "lr_multiplier": g["mup_lr_multiplier"],
            "weight_decay": g["weight_decay"],
            "eps": g["eps"],
            "parameter_elements": sum(p.numel() for p in g["params"]),
        }
        for i, g in enumerate(engine.optimizer.param_groups)
    ]
    by_name = {g["name"]: g for g in engine.optimizer.param_groups}
    assert abs(by_name["hidden_matrix"]["mup_lr_multiplier"] - 1.0 / m_d) < 1e-12
    assert abs(by_name["hyena_filter"]["mup_lr_multiplier"] - 1.0 / m_d) < 1e-12
    assert abs(by_name["hyena_filter"]["weight_decay"]) < 1e-12
    assert abs(by_name["hidden_matrix"]["weight_decay"] - 0.1 * m_d) < 1e-12
    assert abs(by_name["hidden_matrix"]["eps"] - base_eps / (m_d * m_L)) < 1e-18
    assert abs(by_name["emb"]["eps"] - base_eps / m_d) < 1e-18

    write(
        trial / "optimizer-groups.json",
        {
            "groups": group_manifest,
            "base_weight_decay": 0.1,
            "base_eps": base_eps,
            "optimizer": "DeepSpeed FusedAdam adam_w_mode=True; CompleteP (alpha=1) + Bucket-1 Hyena filters",
            "protocol_sha256": ph,
        },
    )

    runid = hashlib.sha256((STUDY + "/" + LW + "/" + tag + "/" + ph).encode()).hexdigest()[:16]
    run = wandb.init(
        entity="ksong_",
        project="dna-scaling",
        id=runid,
        name=f"{STUDY}-{tag}",
        group=STUDY,
        job_type="checkpoint-verification" if "verify" in mode else "smoke" if mode == "smoke" else "train",
        resume="allow",
        config={
            "training_config": yaml.safe_load((ROOT / "configs" / STUDY / f"{name}.yml").read_text()),
            "parameterization": "CompleteP (alpha=1, base 12L w224) + Bucket-1 Hyena filters",
            "protocol_sha256": ph,
            "layers": LAYERS,
            "width": WIDTH,
            "base_layers": adapter.BASE_LAYERS,
            "base_width": adapter.BASE_WIDTH,
            "depth_alpha": adapter.DEPTH_ALPHA,
            "m_L": m_L,
            "m_d": m_d,
            "parameters": actual_count,
            "schedule": "cosine",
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
            "completep_groups": group_manifest,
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
    for pat in ["train/*", "eval/*", "perf/*", "completep/*"]:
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
        print("COMPLETEP_EVAL", STUDY, tag, step, panel, result["genome_macro_nll"], flush=True)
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
            all_ckpts = sorted(
                (x for x in folder.glob("global_step*") if x.is_dir()),
                key=lambda x: int(x.name.replace("global_step", "")),
            )
            keep_recent = set(x.name for x in all_ckpts[-2:])
            keep_perm = {f"global_step{end}"}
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
                "layers": LAYERS,
                "width": WIDTH,
                "parameters": actual_count,
                "base_peak_lr": peak,
                "schedule": "cosine",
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
        if resume > 0:
            old = trial / "training.jsonl"
            if old.exists():
                history = rows(old)
                tail = [r for r in history if r["optimizer_step"] > resume]
                if tail:
                    archive = trial / f"uncheckpointed-before-resume-{time.time_ns()}.jsonl"
                    archive.write_text("".join(json.dumps(r) + "\n" for r in tail))
                    old.write_text("".join(json.dumps(r) + "\n" for r in history if r["optimizer_step"] <= resume))

        if resume == 0:
            eval_at(0, "validation-quick")
            eval_at(0, "training-panel")
            if mode == "train":
                eval_at(0, "validation")

        if mode == "smoke":
            captured = {}
            norm_module = engine.module.sequential[-2]
            handle = norm_module.register_forward_hook(lambda module, args, out: captured.update(norm=out.detach()))
            text = panels["validation-quick"][0]["text"]
            raw = torch.tensor([list(text.encode("ascii")) + [1] * (4097 - len(text))], device="cuda")
            with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
                with torch.no_grad():
                    actual = engine.module((raw[:, :-1], torch.arange(4096, device="cuda")[None, :], None))
                    actual = actual[0] if isinstance(actual, (tuple, list)) else actual
                    embedding = engine.module.sequential[0].word_embeddings.weight
                    assert engine.module.sequential[-1].weight is embedding
                    expected = torch.nn.functional.linear(captured["norm"] / embedding.infshape.width_mult(), embedding)
                    maximum = float((actual.float() - expected.float()).abs().max())
                    assert maximum < 1e-5, maximum
            handle.remove()

            # Verify CompleteP residual branch scaling contract on block 0
            blocks = [m for m in engine.module.sequential if m.__class__.__name__ in ("ParallelBlock", "ParallelBlockPipe")]
            assert len(blocks) == LAYERS
            block0 = blocks[0]
            scale = 1.0 / m_L
            assert abs(engine.module._completep_residual_scale - scale) < 1e-12
            x_test = torch.randn(1, 4096, WIDTH, device="cuda", dtype=torch.bfloat16)
            with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
                with torch.no_grad():
                    y_hooked = block0(x_test)
                saved = list(engine.module._completep_hooks)
                for h in saved:
                    h.remove()
                engine.module._completep_hooks = []
                try:
                    with torch.no_grad():
                        m_out, m_bias = block0.mixer(block0.input_layernorm(x_test))
                        x1 = x_test + scale * (m_out + m_bias)
                        p_out, p_bias = block0.mlp(block0.pre_mlp_layernorm(x1))
                        y_manual = x1 + scale * (p_out + p_bias)
                finally:
                    if scale != 1.0:
                        for mod in blocks:
                            engine.module._completep_hooks.append(
                                mod.mixer.register_forward_hook(adapter._residual_scale_hook(scale))
                            )
                            engine.module._completep_hooks.append(
                                mod.mlp.register_forward_hook(adapter._residual_scale_hook(scale))
                            )
            res_diff = float((y_hooked.float() - y_manual.float()).abs().max())
            assert res_diff < 1e-5, res_diff

            write(
                trial / "forward-contract.json",
                {
                    "tied_readout_max_abs_difference": maximum,
                    "residual_scaling_max_abs_difference": res_diff,
                    "residual_scale": scale,
                    "limit": 1e-5,
                    "attention_softmax_scale": 1.0 / 32.0,
                    "layers": LAYERS,
                    "width": WIDTH,
                    "m_L": m_L,
                    "m_d": m_d,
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
                for g in engine.optimizer.param_groups:
                    gn = g["name"]
                    event[f"completep/{gn}_lr"] = g["lr"]
                    event[f"completep/{gn}_wd"] = g["weight_decay"]
                history.write(json.dumps(event, allow_nan=False) + "\n")
                history.flush()
                run.log(event)
                if step % 25 == 0 or step <= resume + 3:
                    print("COMPLETEP_TRAIN", STUDY, tag, step, loss, base_lr, flush=True)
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
                if step % 250 == 0 or step in [WARMUP, end]:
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
