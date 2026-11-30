"""Generate configs and cases.json for the 5-width 12L CompleteP + Bucket-1 2B-token scaling ladder."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from setup_phase1 import ROOT, make_config

STUDY = "gtdb-completep-12l-2b-v1"
TEMPLATE_12L = ROOT / "configs/gtdb-official-mup-grid-v1/w224-d250m.yml"
STEPS = 61035
WARMUP = 610
NOMINAL = 2_000_000_000

# LPT order (largest first): 5.2M, 14.8M, 26.1M, 57.8M, 102.5M
WIDTH_SPECS = [
    (1024, 1, 33401),
    (768, 2, 33402),
    (512, 3, 33403),
    (384, 4, 33404),
    (224, 5, 33405),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-lr", type=float, default=0.005)
    args = parser.parse_args()
    base_lr = args.base_lr

    cfg_dir = ROOT / "configs" / STUDY
    out_dir = ROOT / "reports" / STUDY
    cfg_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmpl = TEMPLATE_12L.read_text()

    cases = {}
    for idx, (width, prio, port) in enumerate(WIDTH_SPECS):
        name = f"L12-w{width}-d2000m"
        cases[name] = {
            "layers": 12,
            "width": width,
            "schedule": "cosine",
            "nominal_targets": NOMINAL,
            "start_step": 0,
            "steps": STEPS,
            "actual_targets": STEPS * 32768,
            "warmup_steps": WARMUP,
            "base_peak_lr": base_lr,
            "seed": 6200,
            "host": "vivace",
            "priority": prio,
            "master_port": port,
        }
        (cfg_dir / f"{name}.yml").write_text(make_config(tmpl, STUDY, name, 12, width, STEPS, base_lr, port))
        (cfg_dir / f"capture-L12-w{width}.yml").write_text(
            make_config(tmpl, STUDY, "canonical-zero", 12, width, STEPS, base_lr, 33490 + idx)
        )

    (out_dir / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} 12L CompleteP 2B configs (base_lr={base_lr}) for {STUDY}")


if __name__ == "__main__":
    main()
