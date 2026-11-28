"""Generate isolated configs and models.json for cos-bench-all-v1.

Evaluates:
- 2 existing pure-cosine 2B anchors (w512-d2000m, w224-d2000m) on Bio Suite #2/#3/#4A/#4B only
  (they already completed #1 Regulatory in regulatory-bench-full-v1).
- 8 pure-cosine w768/w1024 checkpoints from gtdb-official-mup-cos-v1 on ALL 4 suites (#1, #2, #3, #4A, #4B):
  w768-d1000m, w768-d2000m, and w1024 across all 6 budgets (50M, 100M, 250M, 500M, 1B, 2B).
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "cos-bench-all-v1"
OUT = ROOT / "reports" / STUDY
CFG_DIR = ROOT / "configs" / STUDY

PARAMS_BY_WIDTH = {
    224: 5_223_358,
    512: 26_094_880,
    768: 58_016_688,
    1024: 102_521_408,
}

# (model_id, width, nominal_tokens, step, source_study, run_regulatory, slices)
SPECS = [
    ("w512-d2000m", 512, 2_000_000_000, 61035, "gtdb-official-mup-ext-v1", False, ["anchor_2b_bio_only"]),
    ("w224-d2000m", 224, 2_000_000_000, 61035, "gtdb-official-mup-ext-v1", False, ["anchor_2b_bio_only"]),
    ("w1024-d1000m", 1024, 1_000_000_000, 30517, "gtdb-official-mup-cos-v1", True, ["col_a_1b_cos", "row_w1024_cos"]),
    ("w768-d1000m", 768, 1_000_000_000, 30517, "gtdb-official-mup-cos-v1", True, ["col_a_1b_cos"]),
    ("w1024-d500m", 1024, 500_000_000, 15258, "gtdb-official-mup-cos-v1", True, ["row_w1024_cos"]),
    ("w768-d2000m", 768, 2_000_000_000, 61035, "gtdb-official-mup-cos-v1", True, ["col_2b_cos"]),
    ("w1024-d250m", 1024, 250_000_000, 7629, "gtdb-official-mup-cos-v1", True, ["row_w1024_cos"]),
    ("w1024-d100m", 1024, 100_000_000, 3051, "gtdb-official-mup-cos-v1", True, ["row_w1024_cos"]),
    ("w1024-d50m", 1024, 50_000_000, 1525, "gtdb-official-mup-cos-v1", True, ["row_w1024_cos"]),
    ("w1024-d2000m", 1024, 2_000_000_000, 61035, "gtdb-official-mup-cos-v1", True, ["col_2b_cos", "row_w1024_cos"]),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    models = {}
    for idx, (mid, width, nominal, step, src_study, run_reg, slices) in enumerate(SPECS):
        port = 32701 + idx
        if src_study == "gtdb-official-mup-ext-v1":
            src_cfg = ROOT / "configs/regulatory-bench-full-v1" / f"{mid}.yml"
        else:
            src_cfg = ROOT / "configs" / src_study / f"{mid}.yml"

        cfg_text = src_cfg.read_text()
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
            "priority": idx + 1,
            "layers": 12,
            "width": width,
            "parameters": PARAMS_BY_WIDTH[width],
            "parameterization": "official_mup",
            "schedule": "cosine",
            "base_peak_lr": 0.003,
            "nominal_tokens": nominal,
            "step": step,
            "actual_targets": step * 32768,
            "source_study": src_study,
            "source_cell": mid,
            "run_regulatory": run_reg,
            "slices": slices,
            "master_port": port,
            "family_shapes": "reports/gtdb-official-mup-grid-v1/family-shapes.json",
            "checkpoint_dir": f"checkpoints/{src_study}/w{width}/{mid}",
            "checkpoint_receipt": f"reports/{src_study}/w{width}/{mid}/step{step}-checkpoint.json",
            "validation_endpoint": f"reports/{src_study}/w{width}/{mid}/eval-step{step}-validation.json",
            "source_complete": f"reports/{src_study}/w{width}/{mid}/complete.json",
            "config_path": f"configs/{STUDY}/{mid}.yml",
        }

    manifest = {
        "study": STUDY,
        "description": (
            "Frozen single-GPU evaluation of pure-cosine official-muP checkpoints: "
            "Bio Suite (#2/#3/#4A/#4B) on existing 2B anchors (w224-d2000m, w512-d2000m) + "
            "ALL 4 suites (#1 Regulatory + #2/#3/#4A/#4B) on the 8 key pure-cosine w768/w1024 models "
            "(w768-d1000m/d2000m and w1024-d50m..d2000m)."
        ),
        "models": models,
    }
    (OUT / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(models)} models to {OUT / 'models.json'} and configs to {CFG_DIR}")


if __name__ == "__main__":
    main()
