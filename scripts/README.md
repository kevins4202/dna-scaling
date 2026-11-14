# Experiment backends

Start data preparation, filtering and sequence generation from the [data-pipeline guide](../docs/DATA_PIPELINES.md):

```bash
python -m pipelines.data list
python -m pipelines.data show gtdb-100m
```

The code in this directory is versioned by experiment. Existing paths and contents are retained because running jobs and frozen protocols bind them. The command interface keeps those entry points usable without importing multiple experiment modules into one Python process.

| Folder or entry point | Role |
|---|---|
| `gtdb_study/` | GTDB species/genome splits, original 100M-target corpus, fixed panels and first 5M LR study |
| `gtdb_lr_wd/` | Controlled 5M learning-rate/weight-decay follow-up |
| `gtdb_100m/` | Nested 2B-target corpus and 100M model preparation/training workers |
| `sample_opengenome.py`, `clean_eval_overlap.py`, `audit_dataset.py` | Earlier multi-category sampling/filtering; see the guide for the complete source map |
| `distance/`, `generate_distance2048.py` | Matched continuation panels, small-model generation and analysis |
| `baseline/` | Released Evo2 checkpoint compatibility, full-prefix generation and evaluation |
| `reproduce_cnn/`, `reassess_cnn/`, `cnn/` | Original CNN reproduction, transfer evaluation and frozen-CNN interface |
| `matched_loss/`, `matched_loss_v2/`, `audit_loss/` | Loss-panel construction and loss/numerical diagnostics |
| `training_checks/`, `checkpoint_audit/`, `loss_budget/` | Tiny fitting, native-layout checkpoint diagnosis and budget studies |
| `lr_sweep/`, `lr_sweep_5m/`, `lr_sweep_100m_launch/` | Historical mixed-data LR studies. The old mixed-data 100M preparation remains stopped. |
| `wandb_sync/` | Historical metric import and cloud readback |
| `audit/`, `setup/` | Source/environment provenance and pinned vendor restoration |
| `build_models.py`, `run_model.sh`, `queue_*`, readiness/verification helpers | Original controlled model-family execution |

Earlier CNN data construction and one-time setup/recovery recipes live in `archive/`. Raw DNA, generated outputs, logs and checkpoints are not source code. Do not move a registered backend or rerun it against a completed experiment directory when changing conditions; add a new version instead.
