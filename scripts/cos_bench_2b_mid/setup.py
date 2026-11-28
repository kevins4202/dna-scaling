"""Generate isolated configs and models.json for cos-bench-2b-mid-v1 (w320, w384, w448 at 2B pure cosine)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "cos-bench-2b-mid-v1"
SRC_STUDY = "gtdb-official-mup-2b-mid-v1"
OUT = ROOT / "reports" / STUDY
CFG_DIR = ROOT / "configs" / STUDY

SPECS = [
    ("w320-d2000m", 320, 10_411_060, 1, 32761),
    ("w384-d2000m", 384, 14_852_568, 2, 32762),
    ("w448-d2000m", 448, 20_080_508, 3, 32763),
]

STEP = 61035
NOMINAL = 2_000_000_000


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    models = {}
    for mid, width, params, priority, port in SPECS:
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
            "layers": 12,
            "width": width,
            "parameters": params,
            "parameterization": "official_mup",
            "schedule": "cosine",
            "base_peak_lr": 0.003,
            "nominal_tokens": NOMINAL,
            "step": STEP,
            "actual_targets": STEP * 32768,
            "source_study": SRC_STUDY,
            "source_cell": mid,
            "run_regulatory": True,
            "slices": ["col_2b_cos"],
            "master_port": port,
            "family_shapes": "reports/gtdb-official-mup-grid-v1/family-shapes.json",
            "checkpoint_dir": f"checkpoints/{SRC_STUDY}/w{width}/{mid}",
            "checkpoint_receipt": f"reports/{SRC_STUDY}/w{width}/{mid}/step{STEP}-checkpoint.json",
            "validation_endpoint": f"reports/{SRC_STUDY}/w{width}/{mid}/eval-step{STEP}-validation.json",
            "source_complete": f"reports/{SRC_STUDY}/w{width}/{mid}/complete.json",
            "config_path": f"configs/{STUDY}/{mid}.yml",
        }

    manifest = {
        "study": STUDY,
        "description": (
            "Frozen single-GPU evaluation of ALL 4 suites (#1 Regulatory + #2/#3/#4A/#4B) "
            "on the 3 mid-width 2B pure-cosine models (w320-d2000m, w384-d2000m, w448-d2000m), "
            "completing all 7 widths at both 1B and 2B."
        ),
        "models": models,
    }
    (OUT / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(models)} models to {OUT / 'models.json'} and configs to {CFG_DIR}")


if __name__ == "__main__":
    main()
