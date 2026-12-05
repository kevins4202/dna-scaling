"""Generate isolated eval configs and models.json for bench-completep-24l-2b-v1 (all 5 24L CompleteP @ 2B models)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "bench-completep-24l-2b-v1"
SRC_STUDY = "gtdb-completep-24l-2b-v1"
OUT = ROOT / "reports" / STUDY
CFG_DIR = ROOT / "configs" / STUDY

# Priority: finished models first (w544, w352, w256, w160), then w704 as soon as GPU 0 finishes
SPECS = [
    ("L24-w704-d2000m", 24, 704, 1, 33961),
    ("L24-w544-d2000m", 24, 544, 2, 33962),
    ("L24-w352-d2000m", 24, 352, 3, 33963),
    ("L24-w256-d2000m", 24, 256, 4, 33964),
    ("L24-w160-d2000m", 24, 160, 5, 33965),
]

STEP = 61035
NOMINAL = 2_000_000_000


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    models = {}
    for mid, layers, width, priority, port in SPECS:
        lw = f"L{layers}-w{width}"
        cfg_text = (ROOT / "configs" / SRC_STUDY / f"{mid}.yml").read_text()
        subs = [
            (r"^master_port:\s*\d+$", f"master_port: {port}"),
            (r"^log-dir:\s*.*$", f"log-dir: ../../logs/{STUDY}/{mid}"),
            (r"^save:\s*.*$", "save: null"),
            (r"^train-iters:\s*\d+$", "train-iters: 1"),
            (r"^lr-decay-iters:\s*\d+$", "lr-decay-iters: 1"),
        ]
        for pat, rep in subs:
            cfg_text, n = re.subn(pat, rep, cfg_text, flags=re.M)
            assert n == 1, (mid, pat, n)
        (CFG_DIR / f"{mid}.yml").write_text(cfg_text)

        models[mid] = {
            "model_id": mid,
            "priority": priority,
            "host": "vivace",
            "layers": layers,
            "width": width,
            "parameterization": "completep_alpha1_bucket1",
            "schedule": "cosine",
            "base_peak_lr": 0.005,
            "nominal_tokens": NOMINAL,
            "step": STEP,
            "actual_targets": STEP * 32768,
            "run_distance_diagnosis": True,
            "source_study": SRC_STUDY,
            "source_cell": mid,
            "master_port": port,
            "family_shapes": f"reports/{SRC_STUDY}/family-shapes-L{layers}.json",
            "source_protocol": f"reports/{SRC_STUDY}/protocol.json",
            "checkpoint_dir": f"checkpoints/{SRC_STUDY}/{lw}/{mid}",
            "checkpoint_receipt": f"reports/{SRC_STUDY}/{lw}/{mid}/step{STEP}-checkpoint.json",
            "validation_endpoint": f"reports/{SRC_STUDY}/{lw}/{mid}/eval-step{STEP}-validation.json",
            "source_complete": f"reports/{SRC_STUDY}/{lw}/{mid}/complete.json",
            "config_path": f"configs/{STUDY}/{mid}.yml",
        }

    manifest = {
        "study": STUDY,
        "description": (
            "Frozen single-GPU evaluation of ALL 5 white-box biological suites on all 5 24L CompleteP @ 2B models."
        ),
        "models": models,
    }
    (OUT / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(models)} models to {OUT / 'models.json'} and configs to {CFG_DIR}")


if __name__ == "__main__":
    main()
