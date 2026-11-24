"""Official Microsoft muP APIs with minimal native Hyena construction glue.

No parameter-shape substitution, handwritten optimizer scaling, or handwritten
readout multiplier. Historical checkpoints require their original adapter.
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
sys.path.insert(0, str(ROOT / 'third_party/mup'))
import numpy as np
import torch
import mup
from initialization import initialize_hyena_skip_coefficients

BASE_WIDTH = 224
DELTA_WIDTH = 384
GAUSSIAN_MODULES = {'VocabParallelEmbedding', 'ColumnParallelLinear', 'RowParallelLinear'}


def verify_upstream():
    receipt = json.loads((ROOT / 'third_party/mup/UPSTREAM.json').read_text())
    for name, expected in receipt['unmodified_python_files_sha256'].items():
        assert hashlib.sha256((ROOT / 'third_party/mup' / name).read_bytes()).hexdigest() == expected, name
    return receipt['commit']


def reference_config(config, width):
    """Choose the same native architecture family; shapes come from construction."""
    c = copy.copy(config)
    assert config.num_layers == 12
    head_dim = config.hidden_size // config.num_attention_heads
    assert head_dim == 32 and width % head_dim == 0
    c.num_attention_heads = width // head_dim
    for name in ['num_groups_hyena', 'num_groups_hyena_short',
                 'num_groups_hyena_medium', 'num_groups_hyena_mlp']:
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
    """Replace the native output closure with official MuSharedReadout, still tied."""
    embedding = model.sequential[0].word_embeddings.weight
    before_count = sum(p.numel() for p in model.parameters())
    # Zero-init applies only to the constructor's temporary unused weight. The
    # official constructor then replaces it with the existing embedding Parameter.
    # This avoids consuming RNG and does NOT zero the shared embedding.
    readout = mup.MuSharedReadout(embedding, bias=False, readout_zero_init=True,
                                device=embedding.device, dtype=embedding.dtype)
    model.sequential[-1] = readout
    assert readout.weight is embedding
    assert sum(p.numel() for p in model.parameters()) == before_count
    return readout


def gaussian_specs(model):
    """Read the native base-model initializer constants, rather than scaling shapes."""
    result = {}
    for name, module in model.named_modules():
        if module.__class__.__name__ not in GAUSSIAN_MODULES:
            continue
        initializer = module.init_method
        while isinstance(initializer, functools.partial):
            initializer = initializer.func
        captured = dict(zip(initializer.__code__.co_freevars,
                            [x.cell_contents for x in initializer.__closure__ or ()]))
        assert 'std' in captured and float(captured['std']) > 0, (name, captured)
        result[name] = {'std': float(captured['std']), 'class': module.__class__.__name__}
    assert result, 'No native Gaussian initializer specifications captured'
    return result


def capture_family(builder, config):
    """Construct actual base and wider Hyena models once, then extract official shapes."""
    result = {'schema': 'native-model-family-v1', 'base_width': BASE_WIDTH,
              'delta_width': DELTA_WIDTH, 'layers': 12, 'mup_commit': verify_upstream(),
              'initialization': 'official mup.init.normal_ using native base-model stds; '
                                'native channelwise filter/conv/norm initialization; explicit zero D'}
    with preserve_rng():
        for label, width in [('base', BASE_WIDTH), ('delta', DELTA_WIDTH)]:
            c = reference_config(config, width)
            model = builder(c, use_cache=False)
            initialize_hyena_skip_coefficients(model)
            attach_shared_readout(model)
            result[label + '_shapes'] = {n: list(s) for n, s in mup.get_shapes(model).items()}
            result[label + '_parameter_count'] = sum(p.numel() for p in model.parameters())
            if label == 'base':
                result['gaussian_initializers'] = gaussian_specs(model)
            del model
            gc.collect()
    # Fail on missing/incompatible names in the official inference routine now.
    mup.make_base_shapes(result['base_shapes'], result['delta_shapes'])
    return result


def annotate(model, family):
    assert family.get('schema') == 'native-model-family-v1', 'Capture actual base/delta models first; legacy shape templates are unsupported'
    shapes = mup.make_base_shapes(family['base_shapes'], family['delta_shapes'])
    # We initialize explicitly with mup.init below, so do not rescale old sampled
    # values here. In particular, never rescale and initialize the tied weight twice.
    mup.set_base_shapes(model, shapes, rescale_params=False)
    return [{'name': n, 'shape': list(p.shape), 'infinite_axes': p.infshape.ninf(),
             'width_multiplier': p.infshape.width_mult()}
            for n, p in model.named_parameters()]


def initialize_official(model, family):
    modules = dict(model.named_modules())
    initialized = set()
    for name, spec in family['gaussian_initializers'].items():
        module = modules[name]
        mup.init.normal_(module.weight, std=spec['std'])
        initialized.add(id(module.weight))
    for name, parameter in model.named_parameters():
        if parameter.infshape.ninf() == 2:
            assert id(parameter) in initialized, ('Unaccounted matrix initializer', name)
    return initialize_hyena_skip_coefficients(model)


def unique_parameter_groups(groups, base_lr):
    """Native module traversal repeats tied Parameters; optimize each identity once."""
    seen = {}
    result = []
    for group in groups:
        params = []
        policy = (group.get('lr', base_lr), group.get('weight_decay', 0.))
        for parameter in group['params']:
            if not parameter.requires_grad:
                continue
            if id(parameter) in seen:
                assert seen[id(parameter)] == policy, 'Conflicting policies for a tied parameter'
                continue
            seen[id(parameter)] = policy
            params.append(parameter)
        if params:
            result.append({**group, 'params': params})
    return result


def official_optimizer(groups, base_lr, impl=torch.optim.AdamW, **kwargs):
    # Official MuAdamW delegates to MuAdam(impl=AdamW) with the same default
    # decay convention. Pass the fused AdamW backend through its supported API.
    optimizer = mup.MuAdam(groups, impl=impl, lr=base_lr, **kwargs)
    for group in optimizer.param_groups:
        # Scheduler bookkeeping only. The official optimizer has already chosen
        # every effective LR and decay; no width-based scaling is recomputed here.
        group['mup_lr_multiplier'] = group['lr'] / base_lr
    return optimizer


def scheduled_base_lr(step, peak, total=3051, warmup=31):
    assert 0 <= step <= total
    if step <= warmup:
        return peak * step / warmup
    return peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * (step-warmup)/(total-warmup))))


def apply_lr(groups, base_lr):
    for group in groups:
        group['lr'] = base_lr * group['mup_lr_multiplier']


def configure_forward(model):
    """Required model-specific attention convention; official library does not set it."""
    attention_count = 0
    for module in model.modules():
        if getattr(module, 'use_flash_attention_v2', False):
            assert module.hidden_size_per_attention_head == 32
            module.norm_factor = 32.
            module.attn.softmax_scale = 1 / 32
            attention_count += 1
        if module.__class__.__name__ in ['Embedding', 'EmbeddingPipe']:
            assert not module.use_mup and module.mup_embedding_mult == 1.
    assert attention_count == 1, attention_count


def install(family, report_callback=None):
    import savanna.training as training
    native_get_model = training.get_model
    verify_upstream()
    def get_model(global_config, use_cache=False):
        c = global_config
        assert c.use_mup and c.num_layers == family['layers'] == 12
        c.use_mup = False
        try:
            model = native_get_model(c, use_cache=use_cache)
        finally:
            c.use_mup = True
        attach_shared_readout(model)
        manifest = annotate(model, family)
        assert len(initialize_official(model, family)) == 8
        configure_forward(model)
        if report_callback:
            report_callback(manifest)
        return model
    def get_optimizer(model, global_config):
        c = global_config
        raw = training.get_params_for_weight_decay_optimization(model, c)
        raw = [{**g, 'params': [p for p in g['params'] if p.requires_grad]} for g in raw]
        raw = [g for g in raw if g['params']]
        for group in raw:
            group.setdefault('weight_decay', c.weight_decay)
            for parameter in group['params']:
                if not hasattr(parameter, 'model_parallel'):
                    parameter.model_parallel = False
        from deepspeed.ops.adam import FusedAdam
        raw = unique_parameter_groups(raw, c.lr)
        optimizer = official_optimizer(raw, c.lr, impl=FusedAdam,
                    betas=tuple(c.optimizer['params']['betas']), eps=c.optimizer['params']['eps'],
                    weight_decay=c.weight_decay, adam_w_mode=True)
        return optimizer, optimizer.param_groups
    training.get_model = get_model
    training.get_optimizer = get_optimizer
    return training.setup_model_and_optimizer
