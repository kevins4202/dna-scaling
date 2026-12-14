"""Generate isolated eval configs and models.json for bench-completep-12l-grid-zeroshot-v1 (all 25 low-budget 12L CompleteP checkpoints: 50M..1B x w224..w512)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = 'bench-completep-12l-grid-zeroshot-v1'
OUT = ROOT / 'reports' / STUDY
CFG_DIR = ROOT / 'configs' / STUDY

WIDTHS = [224, 320, 384, 448, 512]
BUDGETS = [
    ('d50m', 50_000_000, 1525),
    ('d100m', 100_000_000, 3051),
    ('d250m', 250_000_000, 7629),
    ('d500m', 500_000_000, 15258),
    ('d1000m', 1_000_000_000, 30517),
]


def source_spec(width: int, btag: str):
    lw = f'L12-w{width}'
    if width == 224 and btag == 'd250m':
        return 'gtdb-completep-p1-lr-v1', f'{lw}-lr5e-3'
    if width == 512 and btag == 'd250m':
        return 'gtdb-completep-p2-xfer-v1', f'{lw}-lr5e-3'
    return 'gtdb-completep-12l-grid-v1', f'{lw}-{btag}'


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    models = {}
    priority = 0
    port = 34101
    # Run largest widths first so 8 GPUs stay balanced at the tail
    for width in reversed(WIDTHS):
        for btag, nominal, step in BUDGETS:
            priority += 1
            lw = f'L12-w{width}'
            mid = f'{lw}-{btag}'
            src_study, src_cell = source_spec(width, btag)
            cfg_text = (ROOT / 'configs' / src_study / f'{src_cell}.yml').read_text()
            subs = [
                (r'^master_port:\s*\d+$', f'master_port: {port}'),
                (r'^log-dir:\s*.*$', f'log-dir: ../../logs/{STUDY}/{mid}'),
                (r'^save:\s*.*$', 'save: null'),
                (r'^train-iters:\s*\d+$', 'train-iters: 1'),
                (r'^lr-decay-iters:\s*\d+$', 'lr-decay-iters: 1'),
            ]
            for pat, rep in subs:
                cfg_text, n = re.subn(pat, rep, cfg_text, flags=re.M)
                assert n == 1, (mid, pat, n)
            (CFG_DIR / f'{mid}.yml').write_text(cfg_text)

            item = {
                'model_id': mid,
                'priority': priority,
                'host': 'vivace',
                'layers': 12,
                'width': width,
                'parameterization': 'completep_alpha1_bucket1',
                'schedule': 'cosine',
                'base_peak_lr': 0.005,
                'nominal_tokens': nominal,
                'step': step,
                'actual_targets': step * 32768,
                'run_generation_structure': False,
                'run_distance_diagnosis': False,
                'source_study': src_study,
                'source_cell': src_cell,
                'master_port': port,
                'family_shapes': f'reports/{src_study}/family-shapes-L12.json',
                'source_protocol': f'reports/{src_study}/protocol.json',
                'checkpoint_dir': f'checkpoints/{src_study}/{lw}/{src_cell}',
                'checkpoint_receipt': f'reports/{src_study}/{lw}/{src_cell}/step{step}-checkpoint.json',
                'validation_endpoint': f'reports/{src_study}/{lw}/{src_cell}/eval-step{step}-validation.json',
                'source_complete': f'reports/{src_study}/{lw}/{src_cell}/complete.json',
                'config_path': f'configs/{STUDY}/{mid}.yml',
            }
            for k in ('family_shapes', 'source_protocol', 'checkpoint_receipt', 'validation_endpoint', 'source_complete'):
                assert (ROOT / item[k]).exists(), (mid, k, item[k])
            assert (ROOT / item['checkpoint_dir'] / f'global_step{step}' / 'mp_rank_00_model_states.pt').exists(), mid
            models[mid] = item
            port += 1

    manifest = {
        'study': STUDY,
        'description': 'Frozen zero-shot biological suite (Coding Mutations + Codon Pos 1/2/3, 3-bp Periodicity, GTDB Test NLL, Regulatory Kosuri+4 controls) on all 25 low-budget 12L CompleteP grid checkpoints (50M..1B x w224..w512).',
        'models': models,
    }
    (OUT / 'models.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Verified and wrote all {len(models)} models to {OUT / "models.json"}')


if __name__ == '__main__':
    main()
