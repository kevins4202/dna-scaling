"""Generate isolated configs and models.json for depth-24l-bench-v1 (24L 100M@2B and 24L 250M@1.25B)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "depth-24l-bench-v1"
OUT = ROOT / "reports" / STUDY
CFG_DIR = ROOT / "configs" / STUDY

MODELS = [
    {
        "model_id": "sp24l-100m-d2000m",
        "priority": 1,
        "layers": 24,
        "width": 704,
        "parameters": 97352024,
        "parameterization": "standard",
        "schedule": "cosine",
        "peak_lr": 0.001,
        "nominal_tokens": 2000000000,
        "step": 61035,
        "actual_targets": 1999994880,
        "source_study": "gtdb-100m-v1",
        "source_cell": "100m-lr1e-3",
        "source_config": "configs/gtdb-100m-v1/100m-lr1e-3.yml",
        "checkpoint_dir": "checkpoints/gtdb-100m-v1/100m-lr1e-3",
        "checkpoint_receipt": "reports/gtdb-100m-v1/100m-lr1e-3/step61035-checkpoint.json",
        "validation_endpoint": "reports/gtdb-100m-v1/100m-lr1e-3/eval-step61035-validation.json",
        "master_port": 32551,
    },
    {
        "model_id": "sp24l-250m-d1250m",
        "priority": 2,
        "layers": 24,
        "width": 1120,
        "parameters": 244334860,
        "parameterization": "standard",
        "schedule": "cosine_unannealed_stop",
        "peak_lr": 0.0003,
        "nominal_tokens": 1250000000,
        "step": 38147,
        "actual_targets": 1250000896,
        "source_study": "gtdb-250m-v1",
        "source_cell": "250m-lr3e-4",
        "source_config": "configs/gtdb-250m-v1/250m-lr3e-4.yml",
        "checkpoint_dir": "checkpoints/gtdb-250m-v1/250m-lr3e-4",
        "checkpoint_receipt": "reports/gtdb-250m-v1/250m-lr3e-4/step38147-checkpoint.json",
        "validation_endpoint": "reports/gtdb-250m-v1/250m-lr3e-4/eval-step38147-validation.json",
        "master_port": 32552,
    },
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    manifest_models = {}
    for m in MODELS:
        mid = m["model_id"]
        cfg_text = (ROOT / m["source_config"]).read_text()
        cfg_text, n1 = re.subn(r"^master_port:\s*\d+$", f"master_port: {m['master_port']}", cfg_text, flags=re.M)
        cfg_text, n2 = re.subn(r"^log-dir:\s*.*$", f"log-dir: ../../logs/{STUDY}/{mid}", cfg_text, flags=re.M)
        cfg_text, n3 = re.subn(r"^save:\s*.*$", "save: null", cfg_text, flags=re.M)
        cfg_text, n4 = re.subn(r"^train-iters:\s*\d+$", "train-iters: 1", cfg_text, flags=re.M)
        cfg_text, n5 = re.subn(r"^lr-decay-iters:\s*\d+$", "lr-decay-iters: 1", cfg_text, flags=re.M)
        assert n1 == n2 == n3 == n4 == n5 == 1, (mid, n1, n2, n3, n4, n5)
        (CFG_DIR / f"{mid}.yml").write_text(cfg_text)

        entry = dict(m)
        entry["config_path"] = f"configs/{STUDY}/{mid}.yml"
        manifest_models[mid] = entry

    manifest = {
        "study": STUDY,
        "description": "Frozen evaluation of pre-existing 24-layer standard-parameterization GTDB models on ALL 4 benchmark suites (#1 Regulatory + #2 Coding Mutations + #3 3-bp Periodicity + #4A GTDB Test NLL + #4B Free Generation)",
        "models": manifest_models,
    }
    (OUT / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(manifest_models)} 24L models to {OUT / 'models.json'}")


if __name__ == "__main__":
    main()
