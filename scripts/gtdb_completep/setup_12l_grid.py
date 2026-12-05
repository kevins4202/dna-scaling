"""Generate configs and cases.json for the 25 remaining 12L CompleteP 5M-26M x 50M-2B fit-grid cells."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from setup_phase1 import ROOT, make_config

STUDY = "gtdb-completep-12l-grid-v1"
TEMPLATE_12L = ROOT / "configs/gtdb-official-mup-grid-v1/w224-d250m.yml"

WIDTHS = [512, 448, 384, 320, 224]
BUDGETS = [
    (2000, 61035, 610, 2_000_000_000),
    (1000, 30517, 305, 1_000_000_000),
    (500, 15258, 153, 500_000_000),
    (250, 7629, 76, 250_000_000),
    (100, 3051, 31, 100_000_000),
    (50, 1525, 15, 50_000_000),
]

# Already completed (p1/p2) or running (gtdb-completep-12l-2b-v1) at base_lr=5e-3
ALREADY_COVERED = {
    (224, 250),   # gtdb-completep-p1-lr-v1/L12-w224/L12-w224-lr5e-3
    (512, 250),   # gtdb-completep-p2-xfer-v1/L12-w512/L12-w512-lr5e-3
    (224, 2000),  # gtdb-completep-12l-2b-v1/L12-w224/L12-w224-d2000m
    (384, 2000),  # gtdb-completep-12l-2b-v1/L12-w384/L12-w384-d2000m
    (512, 2000),  # gtdb-completep-12l-2b-v1/L12-w512/L12-w512-d2000m
}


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
    prio = 0
    port = 33701
    # LPT order: longest budget first, widest model first
    for budget_m, steps, warmup, nominal in BUDGETS:
        for width in WIDTHS:
            if (width, budget_m) in ALREADY_COVERED:
                continue
            prio += 1
            name = f"L12-w{width}-d{budget_m}m"
            cases[name] = {
                "layers": 12,
                "width": width,
                "schedule": "cosine",
                "nominal_targets": nominal,
                "start_step": 0,
                "steps": steps,
                "actual_targets": steps * 32768,
                "warmup_steps": warmup,
                "base_peak_lr": base_lr,
                "seed": 6200,
                "host": "vivace",
                "priority": prio,
                "master_port": port,
            }
            (cfg_dir / f"{name}.yml").write_text(make_config(tmpl, STUDY, name, 12, width, steps, base_lr, port))
            port += 1

    assert len(cases) == 25, len(cases)
    for idx, width in enumerate(WIDTHS):
        (cfg_dir / f"capture-L12-w{width}.yml").write_text(
            make_config(tmpl, STUDY, "canonical-zero", 12, width, 61035, base_lr, 33790 + idx)
        )

    (out_dir / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} 12L CompleteP 5M-26M fit-grid configs (base_lr={base_lr}) for {STUDY}")


if __name__ == "__main__":
    main()
