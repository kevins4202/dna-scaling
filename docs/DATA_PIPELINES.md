# Data preparation and generation

Use this interface from the repository root:

```bash
python -m pipelines.data list
python -m pipelines.data show gtdb-100m
python -m pipelines.data run --dry-run gtdb-100m
```

`list` shows current stages. `list --all` includes older experiments. `show` and `catalog` only read metadata; they do not import CUDA libraries, download data, generate sequences, or train models. `run` executes the selected backend in a separate process from the repository root and forwards arguments without a shell. Data stages use the existing experiment locks so they cannot duplicate a live preparation job.

## Current GTDB workflow

| Step | Command | Inputs | Outputs |
|---|---|---|---|
| Fetch source metadata | `python -m pipelines.data run gtdb-fetch -- --metadata-only` | Pinned OpenGenome2 revision | Metadata CSV and original bounded inspection receipt in `data/gtdb-study-v1/` |
| Fetch raw genomes | `python -m pipelines.data run gtdb-fetch` | Same pinned revision, approximately 25.6 GB archive | `data/gtdb-study-v1/v220_update.tar` |
| Inspect raw genomes | `python -m pipelines.data run gtdb-inspect` | Assembly-named compressed FASTA archive | Bounded JSON inspection on stdout; original receipts remain unchanged |
| Assign genomes to splits | `python -m pipelines.data run gtdb-split` | Metadata and original inspection receipt | Species/assembly manifests in `reports/gtdb-study-v1/` |
| Build the 5M training corpus | `python -m pipelines.data run gtdb-5m` | Original split manifests and raw genomes | Approximately 100M targets, fixed validation/test windows, coordinates, overlap-screen evidence |
| Extend for the 100M model | `python -m pipelines.data run gtdb-100m` | Exact frozen 5M prefix and the same training-only genomes | Approximately 2B targets and unchanged validation/test panels in `data/gtdb-100m-v1/` |

These commands do not start LM training. GPU training workers are separate, versioned experiment entry points. Existing completed output directories are protected by their registered backend checks; use a new experiment version when changing scientific conditions.

The GTDB source is the v220 update cohort at OpenGenome2 revision `84d2a7e690c8bb395d1f4868822dfa031ea561c6`. This is a single prokaryotic source category containing bacteria and archaea. The older v214 archive batches and separate IMG/PR plasmid collection are not part of this primary study.

The metadata assigns 25,359 / 1,409 / 1,409 assemblies to train / validation / test. Three metadata-only assemblies are absent from the archive, leaving 25,357 / 1,409 / 1,408 available assemblies; their original assignments are retained. No genome/species group crosses splits. Selected training windows are uppercase ACGT, stay within contigs, and are deduplicated against exact/reverse-complement windows. Additional windows are screened against fixed heldout windows with minimap2 asm10 at at least 90% query span and 90% alignment identity. This does not establish zero shared conserved sequence across whole genomes.

The approximately 2B-target stream begins with the literal original 5M binary prefix. Both sizes use the same 512-genome full-validation panel, the same 64-genome quick subset, and the same separate test panel. Test loss is excluded from hyperparameter selection. See [GTDB study](GTDB_STUDY.md) and [LR/weight-decay comparison](GTDB_LR_WD.md).

## Where the implementation lives

| Area | Source |
|---|---|
| Canonical command interface and stage registry | `pipelines/data/{cli,registry}.py` |
| Pinned downloads and bounded archive inspection | `pipelines/data/{fetch,inspect_source}.py` |
| Original GTDB grouping, window selection and screening | `scripts/gtdb_study/{create_splits,prepare,verify_data}.py` |
| Nested 2B GTDB extension | `scripts/gtdb_100m/prepare.py` |
| Earlier multi-category sampling and cleanup | `scripts/{sample_opengenome,clean_eval_overlap,audit_dataset,validate_opengenome,repair_euk_sampling,broaden_gtdb_reference}.py` |
| Original and expanded continuation panels | `scripts/distance/{prepare,expanded_data,reference_inventory}.py` |
| Matched loss panels | `scripts/matched_loss/` and `scripts/matched_loss_v2/` |
| Original CNN benchmark and transfer exclusions | `scripts/reproduce_cnn/prepare.py` and `scripts/reassess_cnn/prepare.py` |
| Small-model DNA continuation generation | `scripts/generate_distance2048.py` |
| Released Evo2 DNA generation | `scripts/baseline/generate.py`, with `common.py` and `compat.py` |
| Historical CNN natural/generated pair construction | `archive/cnn-pilot/scripts/` and `archive/cnn-final/scripts/` |
| Earlier subset construction, setup and repair | `archive/initial-setup/scripts/` and `archive/recovery/scripts/` |

Get a machine-readable inventory of every pipeline/support Python and shell source file:

```bash
python -m pipelines.data catalog
```

Every registered backend and its support code is included in Git. Their existing paths are deliberate: experiment protocols bind those paths and file contents, and some jobs are still running. The canonical interface gives new users one starting point while the original files remain versioned backends. Moving or rewriting those files would invalidate the registered protocols. New data stages belong in this registry; new experiments should use a new version.

The previous mixed-data 2B preparation remains stopped. Its source is retained as `mixed-2b-stopped` for reference and cannot be restarted through this interface. Nothing in this cleanup resumes that experiment.

## Earlier evaluation and generation workflows

```bash
python -m pipelines.data list --all
python -m pipelines.data show cnn-original-data
python -m pipelines.data show generate-small
python -m pipelines.data show generate-evo2
```

Historical stages require their original registered prompts, weights, CNN artifacts and environment. GPU generation inherits the configured CUDA environment and device selection from the caller; it does not choose or claim a GPU automatically. The released Evo2 generator retains its full-prefix fallback. The canonical interface does not replace any evaluator, resample completed prompts, or relax any existing overlap threshold.

## Source, manifests and generated artifacts

- `pipelines/`, `scripts/`, `archive/`, `configs/`, and selected provenance under `manifests/` are source-controlled.
- `data/`, `checkpoints/`, `logs/`, installed environments, downloaded vendor source and model-weight binaries are generated or external artifacts and stay outside the code commit.
- `manifests/gtdb-study-v1/` preserves public input receipts, including the exact original inspection input used by split registration. These are reference metadata, not evidence that a fresh clone has prepared data or trained a model.
- Most historical reports are generated outputs. Their absence in a fresh clone does not mean the implementation is missing; generate them using the corresponding registered workflow and its prerequisites.

Restore pinned external packages with `scripts/setup/restore_vendor.sh` and follow the existing environment documentation before GPU work. Backend scientific behavior is preserved, including any registered server-path assumptions. The lightweight command index and tests run with standard-library Python on macOS/Linux without Torch or a GPU.

## Interface tests

```bash
python -m unittest discover -s tests -p 'test_data_pipelines.py' -v
```

The tests cover command forwarding, working-directory isolation, duplicate-job locks, preservation of stopped jobs, safe/resumable source downloads, and bounded FASTA inspection. They do not rerun biological screening or training.
