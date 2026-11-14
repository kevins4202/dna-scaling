"""Named data stages. Existing experiment backends retain their original paths."""
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

ROOT = Path(__file__).resolve().parents[2]

@dataclass(frozen=True)
class Stage:
    name: str
    source: str
    purpose: str
    category: str
    state: str = 'current'
    device: str = 'CPU'
    defaults: Tuple[str, ...] = ()
    lock: str = ''
    example: str = ''

STAGES = (
    Stage('gtdb-fetch', 'pipelines/data/fetch.py', 'Fetch pinned GTDB metadata/archive and the original inspection receipt.', 'sources', lock='logs/gtdb-5m-lr-v1/download.lock', example='run gtdb-fetch -- --metadata-only'),
    Stage('gtdb-inspect', 'pipelines/data/inspect_source.py', 'Inspect assembly-named FASTA members without changing any split.', 'sources', example='run gtdb-inspect -- --archive data/gtdb-study-v1/v220_update.tar'),
    Stage('gtdb-split', 'scripts/gtdb_study/create_splits.py', 'Create the seeded species/assembly train-validation-test assignments.', 'splits', defaults=('--metadata','data/gtdb-study-v1/species_metadata.csv','--inspection','data/gtdb-study-v1/raw-archive-inspection.json','--output','reports/gtdb-study-v1'), lock='logs/gtdb-study-v1/splits.lock'),
    Stage('gtdb-5m', 'scripts/gtdb_study/prepare.py', 'Extract, screen and freeze the approximately 100M-target GTDB stream.', 'training-data', lock='logs/gtdb-5m-lr-v1/queue.lock'),
    Stage('gtdb-100m', 'scripts/gtdb_100m/prepare.py', 'Extend the exact 5M stream prefix to approximately 2B targets.', 'training-data', lock='logs/gtdb-100m-v1/preparation.lock'),
    Stage('opengenome-sample', 'scripts/sample_opengenome.py', 'Sample the earlier multi-category OpenGenome2 mixtures.', 'sources', state='historical', example='run opengenome-sample -- --help'),
    Stage('mixture-clean', 'scripts/clean_eval_overlap.py', 'Original mixed-corpus evaluation-overlap cleanup.', 'filtering', state='historical'),
    Stage('mixture-audit', 'scripts/audit_dataset.py', 'Original category-composition and dataset audit.', 'filtering', state='historical'),
    Stage('distance-panel', 'scripts/distance/prepare.py', 'Prepare the original matched 256+2048 continuation panel.', 'evaluation-data', state='historical'),
    Stage('expanded-distance-panel', 'scripts/distance/expanded_data.py', 'Collect/screen the separate expanded continuation panel.', 'evaluation-data', state='historical', example='run expanded-distance-panel -- collect'),
    Stage('cnn-original-data', 'scripts/reproduce_cnn/prepare.py', 'Prepare the original paired benchmark CNN data and folds.', 'evaluation-data', state='historical'),
    Stage('cnn-transfer-data', 'scripts/reassess_cnn/prepare.py', 'Screen the six-model CNN transfer comparison.', 'evaluation-data', state='historical'),
    Stage('matched-loss-panel', 'scripts/matched_loss_v2/prepare.py', 'Build the earlier matched loss-evaluation panel.', 'evaluation-data', state='historical'),
    Stage('generate-small', 'scripts/generate_distance2048.py', 'Generate continuations from the original small-model family.', 'generation', state='historical', device='GPU'),
    Stage('generate-evo2', 'scripts/baseline/generate.py', 'Generate released Evo2 continuations with full-prefix inference.', 'generation', state='historical', device='GPU'),
    Stage('mixed-2b-stopped', 'scripts/lr_sweep/prepare.py', 'Source of the user-stopped mixed-data 2B preparation; reference only.', 'training-data', state='stopped'),
)

BY_NAME = {stage.name: stage for stage in STAGES}
assert len(BY_NAME) == len(STAGES)

def source_catalog(root=ROOT):
    """List all maintained and historical pipeline/support source, excluding outputs."""
    items = []
    for top in ('pipelines', 'scripts', 'archive'):
        for path in sorted((root/top).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.sh'):
                name = path.relative_to(root).as_posix()
                if name.startswith('archive/'):
                    area = 'historical snapshots'
                elif name.startswith('pipelines/'):
                    area = 'canonical data interface'
                elif '/gtdb_' in name:
                    area = 'GTDB experiments'
                elif '/baseline/' in name or 'generate' in path.name:
                    area = 'generation'
                elif '/distance/' in name or '/matched_loss' in name or '/reassess_cnn/' in name or '/reproduce_cnn/' in name:
                    area = 'evaluation datasets and benchmarks'
                elif '/lr_sweep' in name:
                    area = 'historical mixed-data experiments'
                else:
                    area = 'sampling, filtering and experiment support'
                items.append({'path': name, 'area': area})
    return items
