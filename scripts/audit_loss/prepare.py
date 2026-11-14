import collections
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/training-audit-v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        p = json.loads((OUT / 'protocol.json').read_text())
        for name, expected in p['inputs_sha256'].items():
            assert sha(ROOT / name) == expected, name
        return
    panel = collections.defaultdict(list)
    for line in (ROOT / 'data/mixture-100m-bounded/valid.jsonl').open():
        r = json.loads(line)
        if len(panel[r['category']]) >= 4:
            continue
        text = r['text']
        for offset in range(0, max(1, len(text) - 127), 4096):
            part = text[offset:offset + 4096]
            if len(part) >= 129 and set(part.upper()) <= set('ACGT'):
                panel[r['category']].append({'id': sum(map(len, panel.values())), 'category': r['category'],
                          'source_shard': r['source_shard'], 'source_row': r['source_row'],
                          'source_offset': r.get('source_offset', 0) + offset, 'text': part})
                break
    selected = [r for category in sorted(panel) for r in panel[category]]
    assert len(selected) >= 16
    write(OUT / 'validation-panel.json', selected)
    base = np.zeros(256, dtype=np.int64)
    transitions = np.zeros((4, 4), dtype=np.int64)
    lookup = np.full(256, -1, dtype=np.int64)
    lookup[list(b'ACGT')] = np.arange(4)
    data_summary = {}
    for split in ('train', 'valid', 'test'):
        total = lower = canonical = 0
        counts = collections.Counter()
        for line in (ROOT / f'data/mixture-100m-bounded/{split}.jsonl').open():
            r = json.loads(line)
            raw = np.frombuffer(r['text'].encode(), dtype=np.uint8)
            low = (raw >= 97) & (raw <= 122)
            upper = raw.copy()
            upper[low] -= 32
            total += len(raw)
            lower += int(low.sum())
            canonical += int(np.isin(upper, list(b'ACGT')).sum())
            counts[r['category']] += len(raw)
            if split == 'train':
                base += np.bincount(upper, minlength=256)
                idx = lookup[upper]
                mask = (idx[:-1] >= 0) & (idx[1:] >= 0)
                transitions += np.bincount(idx[:-1][mask] * 4 + idx[1:][mask], minlength=16).reshape(4, 4)
        data_summary[split] = {'characters': total, 'lowercase_fraction': lower / total,
                              'acgt_fraction': canonical / total, 'category_characters': dict(counts),
                              'mean_case_weight_at_0_1': 1 - .9 * lower / total}
    unigram = (base[list(b'ACGT')] + .5) / (base[list(b'ACGT')].sum() + 2)
    bigram = (transitions + .5) / (transitions.sum(axis=1, keepdims=True) + 2)
    baseline = []
    for r in selected:
        idx = lookup[np.frombuffer(r['text'].upper().encode(), dtype=np.uint8)]
        raw = np.frombuffer(r['text'].encode(), dtype=np.uint8)[1:]
        weights = np.where((raw >= 97) & (raw <= 122), .1, 1.)
        nll1 = -np.log(unigram[idx[1:]])
        nll2 = -np.log(bigram[idx[:-1], idx[1:]])
        baseline.append({'id': r['id'], 'category': r['category'], 'unigram_acgt_nll': float(nll1.mean()),
                         'bigram_acgt_nll': float(nll2.mean()), 'uniform_acgt_nll': float(np.log(4)),
                         'weighted_unigram_nll': float((nll1 * weights).mean()),
                         'weighted_bigram_nll': float((nll2 * weights).mean())})
    write(OUT / 'data-and-baselines.json', {'splits': data_summary, 'panel': baseline,
            'training_only_baseline_fit': True, 'baseline_support': 'ACGT conditional, not full 512-token vocabulary'})
    inputs = [ROOT / f'data/mixture-100m-bounded/{s}.jsonl' for s in ('train', 'valid', 'test')]
    inputs += list((ROOT / 'scripts/audit_loss').glob('*.py')) + [ROOT / 'scripts/audit_loss/queue.sh', OUT / 'validation-panel.json']
    for size in ('5m', '10m', '25m', '50m', '100m'):
        inputs += [ROOT / f'configs/models/{size}.yml', ROOT / f'checkpoints/{size}/global_step3051/mp_rank_00_model_states.pt',
                   ROOT / f'checkpoints/{size}/global_step3000/mp_rank_00_model_states.pt']
    inputs += [ROOT / 'vendor/savanna/savanna/training.py', ROOT / 'vendor/savanna/savanna/model/backbone.py']
    write(OUT / 'protocol.json', {'purpose': 'Read-only training/loss audit; no optimizer steps and no modification of original model artifacts.',
          'panel': 'Up to four canonical-ACGT 129-to-4096-character validation windows padded with zero tokens to 4096 inputs; padding targets excluded from loss per category from distinct source records, preserving original case. Diagnostic stratified panel, not original aggregate test loss.',
          'checks': ['Independent PyTorch full-vocabulary next-base CE versus upstream weighted loss',
                     'Strict checkpoint identity and parameter count', 'Parameter changes between steps3000 and3051',
                     'One backward pass without optimizer step to inspect gradient flow',
                     'Causality probe and earlier-history sensitivity with the current last token held fixed'],
          'inputs_sha256': {str(p.relative_to(ROOT)): sha(p) for p in inputs}})
    print('AUDIT_PANEL', len(selected), dict(collections.Counter(r['category'] for r in selected)), flush=True)


if __name__ == '__main__':
    main()
