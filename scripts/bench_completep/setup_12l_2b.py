"""Generate isolated eval configs and models.json for bench-completep-12l-2b-v1 (all 7 12L CompleteP @ 2B models)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "bench-completep-12l-2b-v1"
OUT = ROOT / "reports" / STUDY
CFG_DIR = ROOT / "configs" / STUDY

# Priority: run the 3 poster/paper headline widths (w1024, w512, w224) first, then the remaining 4
SPECS = [
    ("L12-w1024-d2000m", 12, 1024, "gtdb-completep-12l-2b-v1", 1, 33951),
    ("L12-w512-d2000m", 12, 512, "gtdb-completep-12l-2b-v1", 2, 33952),
    ("L12-w224-d2000m", 12, 224, "gtdb-completep-12l-2b-v1", 3, 33953),
    ("L12-w768-d2000m", 12, 768, "gtdb-completep-12l-2b-v1", 4, 33954),
    ("L12-w448-d2000m", 12, 448, "gtdb-completep-12l-grid-v1", 5, 33955),
    ("L12-w384-d2000m", 12, 384, "gtdb-completep-12l-2b-v1", 6, 33956),
    ("L12-w320-d2000m", 12, 320, "gtdb-completep-12l-grid-v1", 7, 33957),
]

STEP = 61035
NOMINAL = 2_000_000_000


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    models = {}
    for mid, layers, width, src_study, priority, port in SPECS:
        lw = f"L{layers}-w{width}"
        cfg_text = (ROOT / "configs" / src_study / f"{mid}.yml").read_text()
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
            "source_study": src_study,
            "source_cell": mid,
            "master_port": port,
            "family_shapes": f"reports/{src_study}/family-shapes-L{layers}.json",
            "source_protocol": f"reports/{src_study}/protocol.json",
            "checkpoint_dir": f"checkpoints/{src_study}/{lw}/{mid}",
            "checkpoint_receipt": f"reports/{src_study}/{lw}/{mid}/step{STEP}-checkpoint.json",
            "validation_endpoint": f"reports/{src_study}/{lw}/{mid}/eval-step{STEP}-validation.json",
            "source_complete": f"reports/{src_study}/{lw}/{mid}/complete.json",
            "config_path": f"configs/{STUDY}/{mid}.yml",
        }

    manifest = {
        "study": STUDY,
        "description": (
            "Frozen single-GPU evaluation of ALL 5 white-box biological suites (Regulatory Kosuri+4 controls, "
            "Coding Mutations + Codon Pos 1/2/3 NLL, 3-bp Periodicity, GTDB Test NLL, Free Generation, "
            "3.0 kb Distance Drift + 5-Prefix Exposure-Bias Diagnosis) on all 7 12L CompleteP @ 2B models."
        ),
        "models": models,
    }
    (OUT / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(models)} models to {OUT / 'models.json'} and configs to {CFG_DIR}")


if __name__ == "__main__":
    main()
