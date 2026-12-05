"""Generate configs and cases.json for the 5-width 24L CompleteP + Bucket-1 2B-token depth ladder."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from setup_phase1 import ROOT, make_config

STUDY = "gtdb-completep-24l-2b-v1"
TEMPLATE_24L = ROOT / "configs/gtdb-24l-mup-2b-v1/w704-d2000m.yml"
STEPS = 61035
WARMUP = 610
NOMINAL = 2_000_000_000

# LPT order (largest first): 97.4M, 58.5M, 24.9M, 13.4M, 5.4M
WIDTH_SPECS = [
    (704, 1, 33801),
    (544, 2, 33802),
    (352, 3, 33803),
    (256, 4, 33804),
    (160, 5, 33805),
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
    tmpl = TEMPLATE_24L.read_text()

    cases = {}
    for idx, (width, prio, port) in enumerate(WIDTH_SPECS):
        name = f"L24-w{width}-d2000m"
        cases[name] = {
            "layers": 24,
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
        (cfg_dir / f"{name}.yml").write_text(make_config(tmpl, STUDY, name, 24, width, STEPS, base_lr, port))
        (cfg_dir / f"capture-L24-w{width}.yml").write_text(
            make_config(tmpl, STUDY, "canonical-zero", 24, width, STEPS, base_lr, 33890 + idx)
        )

    (out_dir / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} 24L CompleteP 2B configs (base_lr={base_lr}) for {STUDY}")


if __name__ == "__main__":
    main()
