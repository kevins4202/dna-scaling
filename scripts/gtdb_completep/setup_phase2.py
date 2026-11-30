"""Generate configs and cases.json for Phase 2 CompleteP transfer gate (2a: 250M width+depth check; 2b: ~100M @ 2B acid test)."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from setup_phase1 import ROOT, make_config

TEMPLATE_12L = ROOT / "configs/gtdb-official-mup-grid-v1/w224-d250m.yml"
TEMPLATE_24L = ROOT / "configs/gtdb-24l-mup-2b-v1/w704-d2000m.yml"


def fmt_lr_tag(lr: float) -> str:
    s = f"{lr:.0e}".replace("e-0", "e-")
    return s


def build_stage2a(base_lr: float) -> None:
    study = "gtdb-completep-p2-xfer-v1"
    cfg_dir = ROOT / "configs" / study
    out_dir = ROOT / "reports" / study
    cfg_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    t12 = TEMPLATE_12L.read_text()
    t24 = TEMPLATE_24L.read_text()
    steps = 7629
    warmup = 76
    nominal = 250_000_000

    # Exact aligned grid {2e-3, 3e-3, 5e-3, 8e-3} matching Phase 1 (12L w224)
    # Priority: 5e-3 and 3e-3 first on both 24L w352 and 12L w512, then 2e-3 and 8e-3
    specs = [
        (24, 352, 0.005, 1, 33201),
        (12, 512, 0.005, 2, 33202),
        (24, 352, 0.003, 3, 33203),
        (12, 512, 0.003, 4, 33204),
        (24, 352, 0.002, 5, 33205),
        (24, 352, 0.008, 6, 33206),
        (12, 512, 0.002, 7, 33207),
        (12, 512, 0.008, 8, 33208),
    ]
    cases = {}
    for layers, width, lr, prio, port in specs:
        name = f"L{layers}-w{width}-lr{fmt_lr_tag(lr)}"
        cases[name] = {
            "layers": layers,
            "width": width,
            "schedule": "cosine",
            "nominal_targets": nominal,
            "start_step": 0,
            "steps": steps,
            "actual_targets": steps * 32768,
            "warmup_steps": warmup,
            "base_peak_lr": lr,
            "base_lr_multiplier": lr / base_lr,
            "seed": 6200,
            "host": "vivace",
            "priority": prio,
            "master_port": port,
        }
        tmpl = t12 if layers == 12 else t24
        (cfg_dir / f"{name}.yml").write_text(make_config(tmpl, study, name, layers, width, steps, lr, port))

    (cfg_dir / "capture-L12-w512.yml").write_text(make_config(t12, study, "canonical-zero", 12, 512, steps, base_lr, 33291))
    (cfg_dir / "capture-L24-w352.yml").write_text(make_config(t24, study, "canonical-zero", 24, 352, steps, base_lr, 33292))
    (out_dir / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} Stage 2a aligned transfer-gate configs (ref base_lr={base_lr}) for {study}")


def build_stage2b(base_lr: float) -> None:
    study = "gtdb-completep-p2-acid-v1"
    cfg_dir = ROOT / "configs" / study
    out_dir = ROOT / "reports" / study
    cfg_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    t12 = TEMPLATE_12L.read_text()
    t24 = TEMPLATE_24L.read_text()
    steps = 61035
    warmup = 610
    nominal = 2_000_000_000

    specs = [
        (24, 704, 1, 33301),
        (12, 1024, 2, 33302),
    ]
    cases = {}
    for layers, width, prio, port in specs:
        name = f"L{layers}-w{width}-d2000m"
        cases[name] = {
            "layers": layers,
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
        tmpl = t12 if layers == 12 else t24
        (cfg_dir / f"{name}.yml").write_text(make_config(tmpl, study, name, layers, width, steps, base_lr, port))

    (cfg_dir / "capture-L12-w1024.yml").write_text(make_config(t12, study, "canonical-zero", 12, 1024, steps, base_lr, 33391))
    (cfg_dir / "capture-L24-w704.yml").write_text(make_config(t24, study, "canonical-zero", 24, 704, steps, base_lr, 33392))
    (out_dir / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} Stage 2b ~100M/2B acid-test configs (base_lr={base_lr}) for {study}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-lr", type=float, required=True)
    args = parser.parse_args()
    build_stage2a(args.base_lr)
    build_stage2b(args.base_lr)


if __name__ == "__main__":
    main()
