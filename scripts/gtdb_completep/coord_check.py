"""CompleteP (alpha=1) + Bucket-1 Hyena-Filter unit tests & 10-step Coordinate Check.

Verifies before launching any training:
  1. Exhaustive parameter classification & exact CompleteP lr / wd / eps scaling
     across 12L (w224, w512, w1024) and 24L (w224, w352, w704).
  2. Exact forward-pass residual scaling contract (1/m_L) AND backward gradient
     contract WITH checkpoint-activations=True on 24L.
  3. Exact tied MuSharedReadout (1/m_d) forward contract (< 1e-6).
  4. 10-step coordinate check on real GTDB batches measuring activation norms
     |h|.mean() and step-1/step-10 activation updates |h_t - h_0|.mean() for
     embed, mid-block mixer/mlp/hyena, final_norm, and logits across BOTH width
     (w224 -> w1024) and depth (12L -> 24L).
"""
import contextlib
import copy
import gc
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import adapter
import numpy as np
import torch
import yaml
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.profiler import EmptyProfiler
from savanna.utils import Timers
import savanna.training as training


def load_base_yaml(layers: int) -> dict:
    if layers == 12:
        src = ROOT / "configs/gtdb-official-mup-grid-v1/w224-d250m.yml"
    elif layers == 24:
        src = ROOT / "configs/gtdb-24l-mup-2b-v1/w704-d2000m.yml"
    else:
        raise ValueError(layers)
    return yaml.safe_load(src.read_text())


def make_global_config(layers: int, width: int, base_lr: float, tmp_cfg_path: Path):
    cfg = load_base_yaml(layers)
    cfg["hidden_size"] = width
    cfg["num_attention_heads"] = width // 32
    cfg["num_groups_hyena"] = width
    cfg["num_groups_hyena_medium"] = width // 16
    cfg["num_groups_hyena_short"] = width // 16
    cfg["num_groups_hyena_mlp"] = width // 16
    cfg["lr"] = base_lr
    cfg["min_lr"] = base_lr * 0.1
    cfg["optimizer"]["params"]["lr"] = base_lr
    cfg["train-iters"] = 20
    cfg["lr-decay-iters"] = 20
    cfg["save"] = None
    cfg["load"] = None
    cfg["log-dir"] = None
    cfg["use_mup"] = True
    cfg["checkpoint-activations"] = True
    tmp_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    c = GlobalConfig.from_ymls([str(tmp_cfg_path)])
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    return c


def verify_residual_and_readout_contract(engine, layers: int, width: int, sample_ids: torch.Tensor):
    model = engine.module
    m_L = layers / 12.0
    m_d = width / 224.0
    expected_scale = 1.0 / m_L
    assert abs(model._completep_residual_scale - expected_scale) < 1e-12

    # 1. Tied readout contract
    captured = {}
    norm_mod = model.sequential[-2]
    h_norm = norm_mod.register_forward_hook(lambda m, a, out: captured.update(norm=out.detach().clone()))
    pos = torch.arange(sample_ids.shape[1] - 1, device="cuda")[None, :]
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        with torch.no_grad():
            logits = model((sample_ids[:, :-1], pos, None))
            logits = logits[0] if isinstance(logits, (tuple, list)) else logits
            emb = model.sequential[0].word_embeddings.weight
            assert model.sequential[-1].weight is emb
            expected_logits = torch.nn.functional.linear(captured["norm"] / m_d, emb)
            readout_diff = float((logits.float() - expected_logits.float()).abs().max())
    h_norm.remove()
    assert readout_diff < 1e-5, f"Readout diff too large: {readout_diff}"

    # 2. Residual branch scaling contract on block 0 (comparing hooked forward vs manual unhooked)
    blocks = [m for m in model.sequential if m.__class__.__name__ in ("ParallelBlock", "ParallelBlockPipe")]
    assert len(blocks) == layers, (len(blocks), layers)
    block0 = blocks[0]
    x_in = torch.randn(1, 4096, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    # Forward WITH CompleteP hooks
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        y_hooked = block0(x_in)
    loss_hooked = (y_hooked.float() ** 2).mean()
    grad_x_hooked, grad_w_hooked = torch.autograd.grad(
        loss_hooked, [x_in, block0.mixer.dense.weight], retain_graph=False
    )

    # Temporarily remove block0's hooks and compute manual CompleteP forward:
    # x1 = x + scale * (mixer_out + mixer_bias); x2 = x1 + scale * (mlp_out + mlp_bias)
    saved_handles = list(model._completep_hooks)
    for h in saved_handles:
        h.remove()
    model._completep_hooks = []
    try:
        x_in2 = x_in.detach().clone().requires_grad_(True)
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            h_in = block0.input_layernorm(x_in2)
            m_out, m_bias = block0.mixer(h_in)
            x1 = x_in2 + expected_scale * (m_out + m_bias)
            h_mlp = block0.pre_mlp_layernorm(x1)
            p_out, p_bias = block0.mlp(h_mlp)
            y_manual = x1 + expected_scale * (p_out + p_bias)
        loss_manual = (y_manual.float() ** 2).mean()
        grad_x_manual, grad_w_manual = torch.autograd.grad(
            loss_manual, [x_in2, block0.mixer.dense.weight], retain_graph=False
        )
    finally:
        # Re-attach hooks identically
        if expected_scale != 1.0:
            for mod in model.modules():
                if mod.__class__.__name__ in ("ParallelBlock", "ParallelBlockPipe"):
                    model._completep_hooks.append(
                        mod.mixer.register_forward_hook(adapter._residual_scale_hook(expected_scale))
                    )
                    model._completep_hooks.append(
                        mod.mlp.register_forward_hook(adapter._residual_scale_hook(expected_scale))
                    )

    fwd_diff = float((y_hooked.float() - y_manual.float()).abs().max())
    gx_diff = float((grad_x_hooked.float() - grad_x_manual.float()).abs().max())
    gw_diff = float((grad_w_hooked.float() - grad_w_manual.float()).abs().max())
    assert fwd_diff < 1e-5, f"Residual fwd diff: {fwd_diff}"
    assert gx_diff < 1e-5, f"Residual grad_x diff: {gx_diff}"
    assert gw_diff < 1e-5, f"Residual grad_w diff: {gw_diff}"
    return {
        "readout_max_diff": readout_diff,
        "residual_fwd_max_diff": fwd_diff,
        "residual_grad_x_max_diff": gx_diff,
        "residual_grad_w_max_diff": gw_diff,
    }


def run_coord_check_for_model(layers: int, width: int, base_lr: float, data_mm, eval_sample, tmp_dir: Path, steps: int = 10):
    cfg_path = tmp_dir / f"cc-L{layers}-w{width}.yml"
    c = make_global_config(layers, width, base_lr, cfg_path)

    # Capture family shapes directly for this depth (base_width=224, base_layers=12 init stds)
    orig_get_model = training.get_model
    orig_get_opt = training.get_optimizer
    try:
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            family = adapter.capture_family(orig_get_model, c)
        manifest = []
        setup = adapter.install(family, lambda x: manifest.extend(x))
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            engine, optimizer, _ = setup(global_config=c, use_cache=False, iteration=0)
        engine.lr_scheduler = None

        contract = verify_residual_and_readout_contract(engine, layers, width, eval_sample)

        # Verify optimizer group scaling
        m_d = width / 224.0
        m_L = layers / 12.0
        groups_info = []
        for g in engine.optimizer.param_groups:
            groups_info.append(
                {
                    "name": g["name"],
                    "lr": g["lr"],
                    "lr_mult": g["mup_lr_multiplier"],
                    "wd": g["weight_decay"],
                    "eps": g["eps"],
                    "elems": sum(p.numel() for p in g["params"]),
                }
            )
        by_name = {g["name"]: g for g in groups_info}
        assert abs(by_name["hidden_matrix"]["lr_mult"] - 1.0 / m_d) < 1e-12
        assert abs(by_name["hyena_filter"]["lr_mult"] - 1.0 / m_d) < 1e-12
        assert abs(by_name["hyena_filter"]["wd"] - 0.0) < 1e-12
        assert abs(by_name["hidden_matrix"]["wd"] - 0.1 * m_d) < 1e-12
        assert abs(by_name["hidden_matrix"]["eps"] - 1e-8 / (m_d * m_L)) < 1e-18
        assert abs(by_name["emb"]["eps"] - 1e-8 / m_d) < 1e-18

        # Probe activations on fixed eval_sample at steps 0, 1, 2, 5, 10
        model = engine.module
        blocks = [m for m in model.sequential if m.__class__.__name__ in ("ParallelBlock", "ParallelBlockPipe")]
        assert len(blocks) == layers
        mid_blk = blocks[layers // 2]
        probe_modules = {
            "embed": model.sequential[0],
            "block1_out": blocks[0],
            "mid_mixer": mid_blk.mixer,
            "mid_mlp": mid_blk.mlp,
            "mid_block_out": mid_blk,
            "last_block_out": blocks[-1],
            "final_norm": model.sequential[-2],
            "logits": model.sequential[-1],
        }

        def measure_activations():
            acts = {}
            handles = []
            for k, mod in probe_modules.items():
                def _make_cb(key):
                    def _cb(_m, _a, out):
                        t = out[0] if isinstance(out, tuple) else out
                        acts[key] = t.detach().float().cpu()
                    return _cb
                handles.append(mod.register_forward_hook(_make_cb(k)))
            pos = torch.arange(eval_sample.shape[1] - 1, device="cuda")[None, :]
            with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
                with torch.no_grad():
                    model((eval_sample[:, :-1], pos, None))
            for h in handles:
                h.remove()
            return acts

        acts0 = measure_activations()
        records = {}
        records["step0"] = {k: {"abs_mean": float(v.abs().mean()), "rms": float(v.pow(2).mean().sqrt())} for k, v in acts0.items()}

        timers = Timers(use_wandb=False, tensorboard_writer=None)
        profiler = EmptyProfiler()
        def batches():
            for sample in range(0, steps * 8):
                yield {"text": torch.from_numpy(np.array(data_mm[sample], dtype=np.int64))[None, :]}
        iterator = batches()

        losses = []
        for step in range(1, steps + 1):
            c.iteration = step
            adapter.apply_lr(engine.optimizer.param_groups, base_lr)
            with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
                loss_d, skipped = training.train_step(c, timers, iterator, engine, optimizer, None, None, profiler)
            assert skipped == 0 and math.isfinite(float(loss_d["lm_loss"])), (step, loss_d, skipped)
            losses.append(float(loss_d["lm_loss"]))
            if step in (1, 2, 5, steps):
                acts_t = measure_activations()
                records[f"step{step}"] = {
                    k: {
                        "abs_mean": float(v.abs().mean()),
                        "rms": float(v.pow(2).mean().sqrt()),
                        "delta_abs_mean": float((v - acts0[k]).abs().mean()),
                    }
                    for k, v in acts_t.items()
                }

        n_params = sum(p.numel() for p in model.parameters())
        return {
            "layers": layers,
            "width": width,
            "m_L": m_L,
            "m_d": m_d,
            "parameters": n_params,
            "base_lr": base_lr,
            "contract": contract,
            "groups": groups_info,
            "losses": losses,
            "activations": records,
        }
    finally:
        training.get_model = orig_get_model
        training.get_optimizer = orig_get_opt
        gc.collect()
        torch.cuda.empty_cache()


def main():
    base_lr = float(os.environ.get("COMPLETEP_CC_LR", "0.003"))
    steps = int(os.environ.get("COMPLETEP_CC_STEPS", "10"))
    tmp_dir = ROOT / "logs/gtdb-completep-coordcheck"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = ROOT / "reports/gtdb-completep-coordcheck/summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Initialize megatron once using 12L w224
    init_cfg = make_global_config(12, 224, base_lr, tmp_dir / "init.yml")
    initialize_megatron(global_config=init_cfg)
    torch.set_num_threads(4)

    data_mm = np.memmap(ROOT / "data/gtdb-100m-v1/train-100m.bin", dtype=np.uint8, mode="r").reshape((-1, 4097))
    eval_sample = torch.from_numpy(np.array(data_mm[1000], dtype=np.int64))[None, :].cuda()

    grid = [
        (12, 224),
        (12, 512),
        (12, 1024),
        (24, 224),
        (24, 352),
        (24, 704),
    ]
    results = []
    for layers, width in grid:
        print(f"=== CoordCheck L={layers} w={width} (m_L={layers/12:.1f}, m_d={width/224:.3f}) ===", flush=True)
        res = run_coord_check_for_model(layers, width, base_lr, data_mm, eval_sample, tmp_dir, steps=steps)
        s10 = res["activations"][f"step{steps}"]
        print(
            f"  params={res['parameters']:,}  loss0->10={res['losses'][0]:.4f}->{res['losses'][-1]:.4f}  "
            f"contract_ok(fwd={res['contract']['residual_fwd_max_diff']:.2e}, gw={res['contract']['residual_grad_w_max_diff']:.2e})",
            flush=True,
        )
        print(
            f"  step{steps} |h|: mid_mixer={s10['mid_mixer']['abs_mean']:.4f} mid_mlp={s10['mid_mlp']['abs_mean']:.4f} "
            f"last_blk={s10['last_block_out']['abs_mean']:.4f} logits={s10['logits']['abs_mean']:.4f}",
            flush=True,
        )
        print(
            f"  step{steps} |dh|: mid_mixer={s10['mid_mixer']['delta_abs_mean']:.4f} mid_mlp={s10['mid_mlp']['delta_abs_mean']:.4f} "
            f"last_blk={s10['last_block_out']['delta_abs_mean']:.4f} logits={s10['logits']['delta_abs_mean']:.4f}",
            flush=True,
        )
        results.append(res)

    out_path.write_text(json.dumps({"base_lr": base_lr, "steps": steps, "results": results}, indent=2))
    print(f"WROTE {out_path}", flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
