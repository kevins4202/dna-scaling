"""Generate isolated configs and models.json for realism-distance-diag-v1 (6 models across size, tokens, and depth)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "realism-distance-diag-v1"
OUT = ROOT / "reports" / STUDY
CFG_DIR = ROOT / "configs" / STUDY

SPECS = [
    {
        "model_id": "w1024-d2000m",
        "priority": 1,
        "layers": 12,
        "width": 1024,
        "parameters": 102_521_408,
        "parameterization": "official_mup",
        "schedule": "cosine",
        "nominal_tokens": 2_000_000_000,
        "step": 61035,
        "source_study": "gtdb-official-mup-cos-v1",
        "source_config": "configs/gtdb-official-mup-cos-v1/w1024-d2000m.yml",
        "family_shapes": "reports/gtdb-official-mup-grid-v1/family-shapes.json",
        "checkpoint_dir": "checkpoints/gtdb-official-mup-cos-v1/w1024/w1024-d2000m",
        "checkpoint_receipt": "reports/gtdb-official-mup-cos-v1/w1024/w1024-d2000m/step61035-checkpoint.json",
        "validation_endpoint": "reports/gtdb-official-mup-cos-v1/w1024/w1024-d2000m/eval-step61035-validation.json",
        "master_port": 32851,
    },
    {
        "model_id": "w224-d2000m",
        "priority": 2,
        "layers": 12,
        "width": 224,
        "parameters": 5_223_358,
        "parameterization": "official_mup",
        "schedule": "cosine",
        "nominal_tokens": 2_000_000_000,
        "step": 61035,
        "source_study": "gtdb-official-mup-ext-v1",
        "source_config": "configs/regulatory-bench-full-v1/w224-d2000m.yml",
        "family_shapes": "reports/gtdb-official-mup-grid-v1/family-shapes.json",
        "checkpoint_dir": "checkpoints/gtdb-official-mup-ext-v1/w224/w224-d2000m",
        "checkpoint_receipt": "reports/gtdb-official-mup-ext-v1/w224/w224-d2000m/step61035-checkpoint.json",
        "validation_endpoint": "reports/gtdb-official-mup-ext-v1/w224/w224-d2000m/eval-step61035-validation.json",
        "master_port": 32852,
    },
    {
        "model_id": "w512-d2000m",
        "priority": 3,
        "layers": 12,
        "width": 512,
        "parameters": 26_094_880,
        "parameterization": "official_mup",
        "schedule": "cosine",
        "nominal_tokens": 2_000_000_000,
        "step": 61035,
        "source_study": "gtdb-official-mup-ext-v1",
        "source_config": "configs/regulatory-bench-full-v1/w512-d2000m.yml",
        "family_shapes": "reports/gtdb-official-mup-grid-v1/family-shapes.json",
        "checkpoint_dir": "checkpoints/gtdb-official-mup-ext-v1/w512/w512-d2000m",
        "checkpoint_receipt": "reports/gtdb-official-mup-ext-v1/w512/w512-d2000m/step61035-checkpoint.json",
        "validation_endpoint": "reports/gtdb-official-mup-ext-v1/w512/w512-d2000m/eval-step61035-validation.json",
        "master_port": 32853,
    },
    {
        "model_id": "sp24l-100m-d2000m",
        "priority": 4,
        "layers": 24,
        "width": 704,
        "parameters": 97_352_024,
        "parameterization": "standard",
        "schedule": "cosine",
        "nominal_tokens": 2_000_000_000,
        "step": 61035,
        "source_study": "gtdb-100m-v1",
        "source_config": "configs/gtdb-100m-v1/100m-lr1e-3.yml",
        "family_shapes": None,
        "checkpoint_dir": "checkpoints/gtdb-100m-v1/100m-lr1e-3",
        "checkpoint_receipt": "reports/gtdb-100m-v1/100m-lr1e-3/step61035-checkpoint.json",
        "validation_endpoint": "reports/gtdb-100m-v1/100m-lr1e-3/eval-step61035-validation.json",
        "master_port": 32854,
    },
    {
        "model_id": "w1024-d500m",
        "priority": 5,
        "layers": 12,
        "width": 1024,
        "parameters": 102_521_408,
        "parameterization": "official_mup",
        "schedule": "cosine",
        "nominal_tokens": 500_000_000,
        "step": 15258,
        "source_study": "gtdb-official-mup-cos-v1",
        "source_config": "configs/gtdb-official-mup-cos-v1/w1024-d500m.yml",
        "family_shapes": "reports/gtdb-official-mup-grid-v1/family-shapes.json",
        "checkpoint_dir": "checkpoints/gtdb-official-mup-cos-v1/w1024/w1024-d500m",
        "checkpoint_receipt": "reports/gtdb-official-mup-cos-v1/w1024/w1024-d500m/step15258-checkpoint.json",
        "validation_endpoint": "reports/gtdb-official-mup-cos-v1/w1024/w1024-d500m/eval-step15258-validation.json",
        "master_port": 32855,
    },
    {
        "model_id": "w1024-d50m",
        "priority": 6,
        "layers": 12,
        "width": 1024,
        "parameters": 102_521_408,
        "parameterization": "official_mup",
        "schedule": "cosine",
        "nominal_tokens": 50_000_000,
        "step": 1525,
        "source_study": "gtdb-official-mup-cos-v1",
        "source_config": "configs/gtdb-official-mup-cos-v1/w1024-d50m.yml",
        "family_shapes": "reports/gtdb-official-mup-grid-v1/family-shapes.json",
        "checkpoint_dir": "checkpoints/gtdb-official-mup-cos-v1/w1024/w1024-d50m",
        "checkpoint_receipt": "reports/gtdb-official-mup-cos-v1/w1024/w1024-d50m/step1525-checkpoint.json",
        "validation_endpoint": "reports/gtdb-official-mup-cos-v1/w1024/w1024-d50m/eval-step1525-validation.json",
        "master_port": 32856,
    },
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    models = {}
    for spec in SPECS:
        mid = spec["model_id"]
        cfg_text = (ROOT / spec["source_config"]).read_text()
        subs = [
            (r"^master_port:\s*\d+$", f"master_port: {spec['master_port']}"),
            (r"^log-dir:\s*.*$", f"log-dir: ../../logs/{STUDY}/{mid}"),
            (r"^save:\s*.*$", "save: null"),
            (r"^train-iters:\s*\d+$", "train-iters: 1"),
            (r"^lr-decay-iters:\s*\d+$", "lr-decay-iters: 1"),
        ]
        for pat, rep in subs:
            cfg_text, n = re.subn(pat, rep, cfg_text, flags=re.M)
            assert n == 1, (mid, pat, n)
        (CFG_DIR / f"{mid}.yml").write_text(cfg_text)

        entry = dict(spec)
        entry["config_path"] = f"configs/{STUDY}/{mid}.yml"
        models[mid] = entry

    manifest = {
        "study": STUDY,
        "description": (
            "CNN-free white-box biological realism vs distance from prompt (3,072 bp = 6 x 512 bp bins) "
            "+ controlled deterioration diagnosis (Exposure Bias: Gen-Prefix-2048 vs Nat-Prefix-2048; "
            "Context Memory: Nat-Prefix-2048/512/128/32) across 6 checkpoints."
        ),
        "models": models,
    }
    (OUT / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(models)} models to {OUT / 'models.json'} and configs to {CFG_DIR}")


if __name__ == "__main__":
    main()
