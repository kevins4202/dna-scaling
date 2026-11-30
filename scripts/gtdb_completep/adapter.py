"""CompleteP (alpha=1) + Bucket-1 Hyena-Filter adapter for 12L & 24L StripedHyena-2.

Base reference architecture: 12L w224 (L_0 = 12, d_0 = 224, ~5.22M params).
Reference specification:
  - Dey et al. (NeurIPS 2025), CompleteP (arXiv:2505.01618), alpha = 1.0,
    with EleutherAI/nanoGPT-mup (branch `completep`) per-group AdamW eps
    scaling (arXiv:2512.22382 fix).
  - Zero-extra-HP StripedHyena-2 adaptation: channelwise Hyena filter/conv
    parameters move from Bucket 2 (lr = base_lr) into Bucket 1b
    (lr = base_lr / m_d, weight_decay = 0.0, eps = hidden_eps), keeping
    Filter LR : Matrix LR = 1 : 1 across all widths and depths.
"""
import copy
import functools
import gc
import hashlib
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/mup"))
import numpy as np
import torch
import mup
from initialization import initialize_hyena_skip_coefficients

BASE_WIDTH = 224
DELTA_WIDTH = 448
BASE_LAYERS = 12
DEPTH_ALPHA = 1.0
HEAD_DIM = 32
GAUSSIAN_MODULES = {"VocabParallelEmbedding", "ColumnParallelLinear", "RowParallelLinear"}

# Exact, exhaustive suffix classification for StripedHyena-2 parameters.
HIDDEN_MATRIX_SUFFIXES = {
    "mixer.dense.weight",
    "mixer.dense_projection.weight",
    "mlp.dense.weight",
    "mlp.dense_projection.weight",
}
HYENA_FILTER_SUFFIXES = {
    "mixer.hyena_proj_conv.short_conv_weight",
    "mixer.mixer.short_conv.short_conv_weight",
    "mlp.hyena_proj_conv.short_conv_weight",
    "mlp.mixer.short_conv.short_conv_weight",
    "mixer.mixer.filter.h",
    "mixer.mixer.filter.R",
    "mixer.mixer.filter.p",
    "mixer.mixer.filter.gamma",
    "mixer.mixer.conv_bias",
}
HIDDEN_NORM_BIAS_SUFFIXES = {
    "input_layernorm.scale",
    "pre_mlp_layernorm.scale",
    "post_attention_layernorm.scale",
    "outer_mlp_layernorm.scale",
    "mixer.dense.bias",
    "mlp.dense.bias",
}


def verify_upstream():
    receipt = json.loads((ROOT / "third_party/mup/UPSTREAM.json").read_text())
    for name, expected in receipt["unmodified_python_files_sha256"].items():
        assert hashlib.sha256((ROOT / "third_party/mup" / name).read_bytes()).hexdigest() == expected, name
    return receipt["commit"]


def expected_counts(num_layers: int):
    assert num_layers % BASE_LAYERS == 0 and num_layers >= BASE_LAYERS, num_layers
    k = num_layers // BASE_LAYERS
    return {"attn_layers": 1 * k, "skip_layers": 8 * k}


def reference_config(config, width: int):
    """Clone config at a reference width (keeping num_layers and group ratios fixed)."""
    c = copy.copy(config)
    head_dim = config.hidden_size // config.num_attention_heads
    assert head_dim == HEAD_DIM and width % head_dim == 0, (head_dim, width)
    c.num_attention_heads = width // head_dim
    for name in [
        "num_groups_hyena",
        "num_groups_hyena_short",
        "num_groups_hyena_medium",
        "num_groups_hyena_mlp",
    ]:
        groups = getattr(config, name)
        assert groups and config.hidden_size % groups == 0, name
        channels_per_group = config.hidden_size // groups
        assert width % channels_per_group == 0, name
        setattr(c, name, width // channels_per_group)
    c.hidden_size = width
    c.use_mup = False
    return c


@contextmanager
def preserve_rng():
    from savanna import mpu

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    tracker_state = {k: v.clone() for k, v in mpu.get_cuda_rng_tracker().get_states().items()}
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        mpu.get_cuda_rng_tracker().set_states(tracker_state)


def attach_shared_readout(model):
    """Replace native output closure with official tied MuSharedReadout."""
    embedding = model.sequential[0].word_embeddings.weight
    before_count = sum(p.numel() for p in model.parameters())
    readout = mup.MuSharedReadout(
        embedding,
        bias=False,
        readout_zero_init=True,
        device=embedding.device,
        dtype=embedding.dtype,
    )
    model.sequential[-1] = readout
    assert readout.weight is embedding
    assert sum(p.numel() for p in model.parameters()) == before_count
    return readout


def base_gaussian_stds(base_width: int = BASE_WIDTH, base_layers: int = BASE_LAYERS):
    """Exact Savanna 12L base Gaussian init stds (small_init + 12L wang_init).

    Depth scaling for L != base_layers is handled by CompleteP's 1 / m_L
    residual branch multiplier, NOT by shrinking RowParallelLinear init by 1/L.
    """
    small_std = math.sqrt(2.0 / (5.0 * base_width))
    wang_base_std = 2.0 / (base_layers * math.sqrt(base_width))
    return {
        "VocabParallelEmbedding": small_std,
        "ColumnParallelLinear": small_std,
        "RowParallelLinear": wang_base_std,
    }


def capture_family(builder, config):
    """Capture base/delta shapes for a given layer count using base_width=224.

    Base Gaussian init stds are ALWAYS anchored to the 12L w224 base model
    so 24L models are never double-shrunk by Savanna's native 1/L wang_init.
    """
    num_layers = int(config.num_layers)
    counts = expected_counts(num_layers)
    result = {
        "schema": "completep-hyena-bucket1-v1",
        "base_width": BASE_WIDTH,
        "delta_width": DELTA_WIDTH,
        "base_layers": BASE_LAYERS,
        "layers": num_layers,
        "depth_alpha": DEPTH_ALPHA,
        "depth_multiplier": float(num_layers) / float(BASE_LAYERS),
        "mup_commit": verify_upstream(),
        "base_gaussian_stds": base_gaussian_stds(BASE_WIDTH, BASE_LAYERS),
        "initialization": (
            "CompleteP (alpha=1) anchored to 12L w224: VocabParallelEmbedding uses "
            "constant 12L small_init std; ColumnParallelLinear and RowParallelLinear "
            "use 12L base stds scaled by 1/sqrt(m_d) via mup.init.normal_ (no 1/L "
            "double-shrinking); explicit 1/m_L residual branch hooks; explicit zero D; "
            "Hyena filters moved to Bucket 1b (lr=base_lr/m_d, wd=0, eps=hidden_eps)."
        ),
    }
    with preserve_rng():
        for label, width in [("base", BASE_WIDTH), ("delta", DELTA_WIDTH)]:
            c = reference_config(config, width)
            model = builder(c, use_cache=False)
            skips = initialize_hyena_skip_coefficients(model)
            assert len(skips) == counts["skip_layers"], (len(skips), counts["skip_layers"])
            attach_shared_readout(model)
            result[label + "_shapes"] = {n: list(s) for n, s in mup.get_shapes(model).items()}
            result[label + "_parameter_count"] = sum(p.numel() for p in model.parameters())
            del model
            gc.collect()
    mup.make_base_shapes(result["base_shapes"], result["delta_shapes"])
    return result


def classify_parameter(name: str, param: torch.nn.Parameter) -> str:
    """Exhaustively classify every StripedHyena-2 parameter into its CompleteP group."""
    if name.endswith("word_embeddings.weight"):
        assert param.infshape.ninf() == 1, (name, param.infshape)
        return "emb"
    if name.endswith(".norm.scale") or name == "norm.scale":
        assert param.infshape.ninf() == 1, (name, param.infshape)
        return "final_norm"
    # Block parameters look like `sequential.<idx>.<suffix>`
    parts = name.split(".", 2)
    suffix = parts[-1] if len(parts) == 3 else name
    if suffix in HIDDEN_MATRIX_SUFFIXES:
        assert param.infshape.ninf() == 2, (name, param.infshape)
        return "hidden_matrix"
    if suffix in HYENA_FILTER_SUFFIXES:
        assert param.infshape.ninf() == 1, (name, param.infshape)
        return "hyena_filter"
    if suffix in HIDDEN_NORM_BIAS_SUFFIXES:
        assert param.infshape.ninf() == 1, (name, param.infshape)
        return "hidden_norm_bias"
    raise ValueError(f"Unhandled parameter in CompleteP classifier: {name} shape={list(param.shape)}")


def annotate(model, family):
    assert family.get("schema") == "completep-hyena-bucket1-v1", family.get("schema")
    shapes = mup.make_base_shapes(family["base_shapes"], family["delta_shapes"])
    mup.set_base_shapes(model, shapes, rescale_params=False)
    manifest = []
    for n, p in model.named_parameters():
        group = classify_parameter(n, p)
        manifest.append(
            {
                "name": n,
                "group": group,
                "shape": list(p.shape),
                "infinite_axes": p.infshape.ninf(),
                "width_multiplier": p.infshape.width_mult(),
            }
        )
    return manifest


def initialize_completep(model, family):
    """Initialize all Gaussian modules from 12L w224 base stds scaled by 1/sqrt(m_d)."""
    stds = family["base_gaussian_stds"]
    initialized = set()
    for name, module in model.named_modules():
        cls = module.__class__.__name__
        if cls not in GAUSSIAN_MODULES:
            continue
        mup.init.normal_(module.weight, std=float(stds[cls]))
        initialized.add(id(module.weight))
    for name, parameter in model.named_parameters():
        if parameter.infshape.ninf() == 2:
            assert id(parameter) in initialized, ("Unaccounted matrix initializer", name)
    return initialize_hyena_skip_coefficients(model)


def _residual_scale_hook(scale: float):
    def hook(_module, _args, output):
        if isinstance(output, tuple):
            out, bias = output
            scaled_bias = bias * scale if bias is not None else None
            return (out * scale, scaled_bias)
        return output * scale

    return hook


def configure_forward(model, num_layers: int):
    """Configure 1/d_head attention scaling and CompleteP 1/m_L residual branch hooks."""
    counts = expected_counts(num_layers)
    m_L = float(num_layers) / float(BASE_LAYERS)
    residual_scale = 1.0 / (m_L ** DEPTH_ALPHA)

    attention_count = 0
    block_count = 0
    hooks = []
    for module in model.modules():
        if getattr(module, "use_flash_attention_v2", False):
            assert module.hidden_size_per_attention_head == HEAD_DIM
            module.norm_factor = float(HEAD_DIM)
            module.attn.softmax_scale = 1.0 / float(HEAD_DIM)
            attention_count += 1
        if module.__class__.__name__ in ["Embedding", "EmbeddingPipe"]:
            assert not module.use_mup and module.mup_embedding_mult == 1.0
        if module.__class__.__name__ in ("ParallelBlock", "ParallelBlockPipe"):
            assert module.prenorm and module.pre_mlp_norm
            assert not module.postnorm and not module.outer_mlp_norm
            assert module.hidden_dropout == 0.0
            assert not isinstance(module.mlp, torch.nn.Identity)
            assert module.mlp_type == "short_hyena"
            block_count += 1
            if residual_scale != 1.0:
                hooks.append(module.mixer.register_forward_hook(_residual_scale_hook(residual_scale)))
                hooks.append(module.mlp.register_forward_hook(_residual_scale_hook(residual_scale)))

    assert attention_count == counts["attn_layers"], (attention_count, counts["attn_layers"])
    assert block_count == num_layers, (block_count, num_layers)
    model._completep_residual_scale = residual_scale
    model._completep_hooks = hooks
    return residual_scale, hooks


def build_completep_param_groups(model, base_lr: float, base_wd: float, base_eps: float, num_layers: int, width: int):
    """Build CompleteP (alpha=1) + Bucket-1 Hyena-Filter optimizer param groups.

    Width multiplier: m_d = width / 224.0
    Depth multiplier: m_L = num_layers / 12.0
    Depth exponent:   alpha = 1.0
      - depth_lr_scaling = m_L ** (alpha - 1) = 1.0
      - width_lr_scaling = 1.0 / m_d
      - emb_unemb_eps    = base_eps / m_d
      - hidden_eps       = base_eps / (m_d * m_L ** alpha)
    """
    m_d = float(width) / float(BASE_WIDTH)
    m_L = float(num_layers) / float(BASE_LAYERS)
    depth_lr_scale = m_L ** (DEPTH_ALPHA - 1.0)
    width_lr_scale = 1.0 / m_d
    emb_unemb_eps = float(base_eps) / m_d
    hidden_eps = float(base_eps) / (m_d * (m_L ** DEPTH_ALPHA))

    buckets = {
        "emb": [],
        "final_norm": [],
        "hidden_matrix": [],
        "hyena_filter": [],
        "hidden_norm_bias": [],
    }
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in seen:
            continue
        seen.add(id(p))
        if not hasattr(p, "model_parallel"):
            p.model_parallel = False
        g = classify_parameter(name, p)
        assert abs(p.infshape.width_mult() - m_d) < 1e-12, (name, p.infshape.width_mult(), m_d)
        buckets[g].append(p)

    specs = [
        ("emb", 1.0, float(base_wd), emb_unemb_eps),
        ("final_norm", 1.0, 0.0, emb_unemb_eps),
        ("hidden_matrix", width_lr_scale * depth_lr_scale, float(base_wd) * m_d, hidden_eps),
        ("hyena_filter", width_lr_scale * depth_lr_scale, 0.0, hidden_eps),
        ("hidden_norm_bias", depth_lr_scale, 0.0, hidden_eps),
    ]
    groups = []
    for gname, lr_mult, wd, eps in specs:
        params = buckets[gname]
        assert params, f"Empty CompleteP param group: {gname}"
        groups.append(
            {
                "name": gname,
                "params": params,
                "lr": float(base_lr) * lr_mult,
                "mup_lr_multiplier": lr_mult,
                "weight_decay": wd,
                "eps": eps,
            }
        )
    return groups


def scheduled_base_lr(step: int, peak: float, total: int, warmup: int) -> float:
    assert 0 <= step <= total
    if step <= warmup:
        return peak * step / warmup
    return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / (total - warmup))))


def apply_lr(groups, base_lr: float):
    for group in groups:
        group["lr"] = float(base_lr) * float(group["mup_lr_multiplier"])


def install(family, report_callback=None):
    import savanna.training as training

    native_get_model = training.get_model
    verify_upstream()

    def get_model(global_config, use_cache=False):
        c = global_config
        assert c.use_mup and int(c.num_layers) == int(family["layers"])
        counts = expected_counts(int(c.num_layers))
        c.use_mup = False
        try:
            model = native_get_model(c, use_cache=use_cache)
        finally:
            c.use_mup = True
        attach_shared_readout(model)
        manifest = annotate(model, family)
        skips = initialize_completep(model, family)
        assert len(skips) == counts["skip_layers"], (len(skips), counts["skip_layers"])
        configure_forward(model, int(c.num_layers))
        if report_callback:
            report_callback(manifest)
        return model

    def get_optimizer(model, global_config):
        c = global_config
        from deepspeed.ops.adam import FusedAdam

        groups = build_completep_param_groups(
            model,
            base_lr=float(c.lr),
            base_wd=float(c.weight_decay),
            base_eps=float(c.optimizer["params"]["eps"]),
            num_layers=int(c.num_layers),
            width=int(c.hidden_size),
        )
        optimizer = FusedAdam(
            groups,
            lr=float(c.lr),
            betas=tuple(c.optimizer["params"]["betas"]),
            eps=float(c.optimizer["params"]["eps"]),
            weight_decay=float(c.weight_decay),
            adam_w_mode=True,
        )
        return optimizer, optimizer.param_groups

    training.get_model = get_model
    training.get_optimizer = get_optimizer
    return training.setup_model_and_optimizer
