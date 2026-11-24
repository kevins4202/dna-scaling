"""Generate configs and cases manifest for gtdb-official-mup-w1024-v1 (102.5M WSD across 50M-2B)."""
from pathlib import Path
import json
import shutil
import yaml

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-official-mup-w1024-v1"
CFG_DIR = ROOT / "configs" / STUDY
OUT_DIR = ROOT / "reports" / STUDY
TEMPLATE_YML = ROOT / "configs/gtdb-official-mup-grid-v1/w512-d1000m.yml"
FAMILY_SRC = ROOT / "reports/gtdb-official-mup-grid-v1/family-shapes.json"

WIDTH = 1024
PARAMS = 102_521_408

WSD_BRANCHES = [
    ("d50m", 50_000_000, 1220, 1525),
    ("d100m", 100_000_000, 2441, 3051),
    ("d250m", 250_000_000, 6103, 7629),
    ("d500m", 500_000_000, 12206, 15258),
    ("d1000m", 1_000_000_000, 24414, 30517),
    ("d2000m", 2_000_000_000, 48828, 61035),
]


def make_config(base: dict, name: str, steps: int, port: int) -> dict:
    c = dict(base)
    c["hidden_size"] = WIDTH
    c["num_attention_heads"] = WIDTH // 32
    c["num_groups_hyena"] = WIDTH
    c["num_groups_hyena_medium"] = WIDTH // 16
    c["num_groups_hyena_mlp"] = WIDTH // 16
    c["num_groups_hyena_short"] = WIDTH // 16
    c["train-iters"] = steps
    c["lr-decay-iters"] = steps
    c["master_port"] = port
    c["save"] = f"../../checkpoints/{STUDY}/w{WIDTH}/{name}"
    c["log-dir"] = f"../../logs/{STUDY}/w{WIDTH}/{name}"
    return c


def main() -> None:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FAMILY_SRC, OUT_DIR / "family-shapes.json")

    base = yaml.safe_load(TEMPLATE_YML.read_text())
    cases: dict[str, dict] = {}
    port = 32321

    branch_steps = [b[2] for b in WSD_BRANCHES]
    trunk_steps = max(branch_steps)  # 48,828
    cases["w1024-wsd-trunk"] = {
        "width": WIDTH,
        "parameters": PARAMS,
        "schedule": "wsd_trunk",
        "nominal_targets": 1_600_000_000,
        "start_step": 0,
        "steps": trunk_steps,
        "actual_targets": trunk_steps * 32768,
        "warmup_steps": 31,
        "branch_checkpoints": branch_steps,
        "base_peak_lr": 0.003,
        "seed": 6200,
        "host": "vivace",
        "priority": 1,
    }
    (CFG_DIR / "w1024-wsd-trunk.yml").write_text(yaml.safe_dump(make_config(base, "w1024-wsd-trunk", trunk_steps, port), sort_keys=True))
    port += 1

    for idx, (tag, nominal, start_step, end_step) in enumerate(WSD_BRANCHES):
        name = f"w1024-wsd-{tag}"
        cases[name] = {
            "width": WIDTH,
            "parameters": PARAMS,
            "schedule": "wsd_decay",
            "trunk_cell": "w1024-wsd-trunk",
            "nominal_targets": nominal,
            "start_step": start_step,
            "steps": end_step,
            "decay_steps": end_step - start_step,
            "actual_targets": end_step * 32768,
            "warmup_steps": 31,
            "base_peak_lr": 0.003,
            "seed": 6200,
            "host": "vivace",
            "priority": 2 + idx,
        }
        (CFG_DIR / f"{name}.yml").write_text(yaml.safe_dump(make_config(base, name, end_step, port), sort_keys=True))
        port += 1

    (OUT_DIR / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} configs and cases.json for {STUDY}")


if __name__ == "__main__":
    main()
