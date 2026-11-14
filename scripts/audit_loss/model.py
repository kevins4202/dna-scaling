import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import get_model
from savanna.model.backbone import reweighted_cross_entropy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import ROOT, OUT, sha, write


def summarize(values):
    return {'count': len(values), 'mean': float(np.mean(values)), 'maximum': float(np.max(values))}


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '7'
    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    initialize_megatron(global_config=c)
    torch.set_num_threads(4)
    model = get_model(global_config=c, use_cache=False)
    size = Path(c.save).name
    assert size in ('5m', '10m', '25m', '50m', '100m')
    protocol = json.loads((OUT / 'protocol.json').read_text())
    for name in [f'configs/models/{size}.yml', f'checkpoints/{size}/global_step3051/mp_rank_00_model_states.pt',
                 f'checkpoints/{size}/global_step3000/mp_rank_00_model_states.pt']:
        assert sha(ROOT / name) == protocol['inputs_sha256'][name]
    state = torch.load(ROOT / f'checkpoints/{size}/global_step3051/mp_rank_00_model_states.pt', map_location='cpu', weights_only=False)
    previous = torch.load(ROOT / f'checkpoints/{size}/global_step3000/mp_rank_00_model_states.pt', map_location='cpu', weights_only=False)
    assert state['iteration'] == 3051 and previous['iteration'] == 3000
    model.load_state_dict(state['module'], strict=True)
    changes = []
    for name, value in state['module'].items():
        other = previous['module'][name]
        if not value.is_floating_point():
            continue
        delta = value.float() - other.float()
        changes.append({'name': name, 'elements': value.numel(), 'changed_elements': int((value != other).sum()),
                        'relative_l2_change': float(delta.norm() / other.float().norm().clamp_min(1e-30))})
    model = model.cuda().to(torch.bfloat16).eval()
    panel = json.loads((OUT / 'validation-panel.json').read_text())
    allowed = torch.tensor(list(b'ACGT'), device='cuda')

    def forward(tokens):
        positions = torch.arange(tokens.shape[1], device='cuda')[None, :]
        out = model((tokens, positions, None))
        return out if isinstance(out, torch.Tensor) else out[0]

    def batch(row):
        chars = list(row['text'].encode())
        raw = torch.tensor([chars + [0] * (4097 - len(chars))], device='cuda', dtype=torch.long)
        mask = torch.zeros((1, 4096), device='cuda')
        mask[:, :len(chars) - 1] = 1
        return raw, mask

    metrics, history = [], []
    with torch.no_grad():
        for j, row in enumerate(panel):
            raw, mask = batch(row)
            end = len(row['text']) - 1
            inputs = raw[:, :-1].clone()
            inputs[(inputs >= 97) & (inputs <= 122)] -= 32
            target = raw[:, 1:].clone()
            lower = (target >= 97) & (target <= 122)
            target[lower] -= 32
            logits = forward(inputs)
            assert torch.isfinite(logits).all()
            nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1), reduction='none').reshape_as(target)
            weights = torch.where(lower, .1, 1.) * mask
            independently_weighted = (nll * weights).sum() / mask.sum()
            upstream = reweighted_cross_entropy(logits, (raw[:, 1:], mask), lowercase_weight=.1, normalize_per_batch=False)
            discrepancy = abs(float(upstream) - float(independently_weighted))
            assert discrepancy < 1e-5, discrepancy
            conditional = -torch.log_softmax(logits.float()[..., allowed], dim=-1).gather(-1, torch.searchsorted(allowed, target).clamp(max=3).unsqueeze(-1)).squeeze(-1)
            metrics.append({'id': row['id'], 'category': row['category'], 'lowercase_fraction': float((lower.float() * mask).sum() / mask.sum()),
                            'unweighted_full_vocab_nll': float((nll * mask).sum() / mask.sum()), 'upstream_weighted_nll': float(upstream),
                            'weighted_normalized_by_weight_sum': float((nll * weights).sum() / weights.sum()),
                            'acgt_conditional_nll': float((conditional * mask).sum() / mask.sum()), 'independent_loss_difference': discrepancy})
            if j < 8:
                generator = torch.Generator(device='cuda').manual_seed(9000 + j)
                real_prob = torch.softmax(logits[0, end - 1].float(), dim=-1)
                item = {'id': row['id'], 'real_last_token_nll': float(nll[0, end - 1])}
                for keep in (1, min(128, end - 1)):
                    modified = inputs.clone()
                    perm = torch.randperm(end - keep, generator=generator, device='cuda')
                    modified[:, :end - keep] = inputs[:, perm]
                    z = forward(modified)
                    p = torch.softmax(z[0, end - 1].float(), dim=-1)
                    item[f'shuffled_history_keep_last_{keep}_prob_l1'] = float((p - real_prob).abs().sum())
                    item[f'shuffled_history_keep_last_{keep}_last_nll'] = float(F.cross_entropy(z[:, end - 1].float(), target[:, end - 1]))
                altered = inputs.clone()
                altered[:, 2048:] = inputs[:, 2048:].flip(-1)
                alternative = forward(altered)
                item['causal_prefix_max_logit_difference'] = float((alternative[:, :2048].float() - logits[:, :2048].float()).abs().max())
                history.append(item)
    model.zero_grad(set_to_none=True)
    raw, mask = batch(panel[0])
    inputs = raw[:, :-1].clone()
    inputs[(inputs >= 97) & (inputs <= 122)] -= 32
    logits = forward(inputs)
    loss = reweighted_cross_entropy(logits, (raw[:, 1:], mask), lowercase_weight=.1, normalize_per_batch=False)
    loss.backward()
    gradients = []
    for name, p in model.named_parameters():
        g = p.grad
        gradients.append({'name': name, 'elements': p.numel(), 'requires_grad': p.requires_grad,
                          'gradient_present': g is not None, 'nonzero_gradient_elements': int(torch.count_nonzero(g)) if g is not None else 0,
                          'gradient_l2': float(g.float().norm()) if g is not None else 0,
                          'finite_gradient': bool(torch.isfinite(g).all()) if g is not None else True})
    assert all(r['finite_gradient'] for r in gradients)
    assert all(torch.equal(v.detach().cpu(), state['module'][k].to(v.dtype)) for k, v in model.state_dict().items())
    numeric_keys = ['unweighted_full_vocab_nll', 'upstream_weighted_nll', 'weighted_normalized_by_weight_sum', 'acgt_conditional_nll']
    report = {'model': size, 'parameters': sum(p.numel() for p in model.parameters()), 'hidden_size': c.hidden_size,
              'strict_reload': True, 'checkpoint_step': state['iteration'], 'previous_checkpoint_step': previous['iteration'],
              'reported_to_upper': c.to_upper, 'lowercase_loss_reweighting': c.lowercase_loss_reweighting,
              'panel_records': len(panel), 'panel_token_count': sum(len(r['text']) - 1 for r in panel),
              'panel_means': {k: float(np.mean([r[k] for r in metrics])) for k in numeric_keys},
              'metrics': metrics, 'parameter_changes': changes, 'gradient_flow': gradients, 'history_sensitivity': history,
              'parameters_unchanged_by_audit': True, 'optimizer_steps_taken': 0,
              'protocol_sha256': sha(OUT / 'protocol.json')}
    write(OUT / f'{size}.json', report)
    print('AUDIT_MODEL_COMPLETE', size, report['panel_means'], flush=True)
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
