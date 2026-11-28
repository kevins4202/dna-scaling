"""Generate isolated configs and models.json for bench-24l-mup-2b-v1 (ALL 4 suites + distance/diagnosis on all 7 24L 2B models)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "bench-24l-mup-2b-v1"
SRC_STUDY = "gtdb-24l-mup-2b-v1"
OUT = ROOT / "reports" / STUDY
CFG_DIR = ROOT / "configs" / STUDY

# Priority ordered by expected training completion time per host
SPECS = [
    ("w352-d2000m", 352, "vivace", 1, 32951),
    ("w320-d2000m", 320, "vivace", 2, 32952),
    ("w544-d2000m", 544, "vivace", 3, 32953),
    ("w704-d2000m", 704, "vivace", 4, 32954),
    ("w256-d2000m", 256, "allegro", 5, 32955),
    ("w224-d2000m", 224, "allegro", 6, 32956),
    ("w160-d2000m", 160, "allegro", 7, 32957),
]

STEP = 61035
NOMINAL = 2_000_000_000


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    models = {}
    for mid, width, host, priority, port in SPECS:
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
            "host": host,
            "layers": 24,
            "width": width,
            "parameterization": "official_mup",
            "schedule": "cosine",
            "base_peak_lr": 0.005,
            "nominal_tokens": NOMINAL,
            "step": STEP,
            "actual_targets": STEP * 32768,
            "source_study": SRC_STUDY,
            "source_cell": mid,
            "master_port": port,
            "family_shapes": "reports/gtdb-24l-mup-5m-lr-v1/family-shapes.json",
            "source_protocol": f"reports/{SRC_STUDY}/protocol.json",
            "checkpoint_dir": f"checkpoints/{SRC_STUDY}/w{width}/{mid}",
            "checkpoint_receipt": f"reports/{SRC_STUDY}/w{width}/{mid}/step{STEP}-checkpoint.json",
            "validation_endpoint": f"reports/{SRC_STUDY}/w{width}/{mid}/eval-step{STEP}-validation.json",
            "source_complete": f"reports/{SRC_STUDY}/w{width}/{mid}/complete.json",
            "config_path": f"configs/{STUDY}/{mid}.yml",
        }

    manifest = {
        "study": STUDY,
        "description": (
            "Frozen single-GPU evaluation of ALL 4 biological benchmark suites (#1 Regulatory, #2 Coding Mutations, "
            "#3 3-bp Periodicity, #4A GTDB Test NLL, #4B Free Generation) PLUS Distance-from-Prompt (3,072 bp) "
            "and Controlled Exposure-Bias/Context Diagnosis on all 7 24-layer official-muP 2B models."
        ),
        "models": models,
    }
    (OUT / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(models)} models to {OUT / 'models.json'} and configs to {CFG_DIR}")


if __name__ == "__main__":
    main()
