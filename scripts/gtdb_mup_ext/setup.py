"""Generate configs and cases manifest for gtdb-official-mup-ext-v1 (2B anchors + w768 WSD)."""
from pathlib import Path
import json
import shutil
import yaml

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-official-mup-ext-v1"
CFG_DIR = ROOT / "configs" / STUDY
OUT_DIR = ROOT / "reports" / STUDY
TEMPLATE_YML = ROOT / "configs/gtdb-official-mup-grid-v1/w512-d1000m.yml"
FAMILY_SRC = ROOT / "reports/gtdb-official-mup-grid-v1/family-shapes.json"

PARAMS_BY_WIDTH = {
    224: 5_223_358,
    512: 26_094_880,
    768: 58_016_688,
}

# Exact 20% cooldown WSD branch points on the shared w768 trunk (steps 0 -> 48,828)
WSD_BRANCHES = [
    ("d50m", 50_000_000, 1220, 1525),
    ("d100m", 100_000_000, 2441, 3051),
    ("d250m", 250_000_000, 6103, 7629),
    ("d500m", 500_000_000, 12206, 15258),
    ("d1000m", 1_000_000_000, 24414, 30517),
    ("d2000m", 2_000_000_000, 48828, 61035),
]


def make_config(base: dict, name: str, width: int, steps: int, port: int) -> dict:
    assert width % 32 == 0 and width % 16 == 0
    c = dict(base)
    c["hidden_size"] = width
    c["num_attention_heads"] = width // 32
    c["num_groups_hyena"] = width
    c["num_groups_hyena_medium"] = width // 16
    c["num_groups_hyena_mlp"] = width // 16
    c["num_groups_hyena_short"] = width // 16
    c["train-iters"] = steps
    c["lr-decay-iters"] = steps
    c["master_port"] = port
    c["save"] = f"../../checkpoints/{STUDY}/w{width}/{name}"
    c["log-dir"] = f"../../logs/{STUDY}/w{width}/{name}"
    return c


def main() -> None:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FAMILY_SRC, OUT_DIR / "family-shapes.json")

    base = yaml.safe_load(TEMPLATE_YML.read_text())
    cases: dict[str, dict] = {}
    port = 32301

    # 1. Independent cosine 2B anchors for w224 and w512 (both on vivace)
    for name, width, host, prio in [
        ("w512-d2000m", 512, "vivace", 2),
        ("w224-d2000m", 224, "vivace", 3),
    ]:
        steps = 61035
        warmup = 610  # round(0.01 * 61035)
        cases[name] = {
            "width": width,
            "parameters": PARAMS_BY_WIDTH[width],
            "schedule": "cosine",
            "nominal_targets": 2_000_000_000,
            "start_step": 0,
            "steps": steps,
            "actual_targets": steps * 32768,
            "warmup_steps": warmup,
            "base_peak_lr": 0.003,
            "seed": 6200,
            "host": host,
            "priority": prio,
        }
        cfg = make_config(base, name, width, steps, port)
        (CFG_DIR / f"{name}.yml").write_text(yaml.safe_dump(cfg, sort_keys=True))
        port += 1

    # 2. w768 (58M) shared WSD trunk on vivace (warmup 31, constant 0.003 through 48,828)
    branch_steps = [b[2] for b in WSD_BRANCHES]
    trunk_steps = max(branch_steps)  # 48,828
    cases["w768-wsd-trunk"] = {
        "width": 768,
        "parameters": PARAMS_BY_WIDTH[768],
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
    cfg = make_config(base, "w768-wsd-trunk", 768, trunk_steps, port)
    (CFG_DIR / "w768-wsd-trunk.yml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    port += 1

    # 3. Six w768 WSD 20% cosine cooldown branches on vivace
    for idx, (tag, nominal, start_step, end_step) in enumerate(WSD_BRANCHES):
        name = f"w768-wsd-{tag}"
        cases[name] = {
            "width": 768,
            "parameters": PARAMS_BY_WIDTH[768],
            "schedule": "wsd_decay",
            "trunk_cell": "w768-wsd-trunk",
            "nominal_targets": nominal,
            "start_step": start_step,
            "steps": end_step,
            "decay_steps": end_step - start_step,
            "actual_targets": end_step * 32768,
            "warmup_steps": 31,
            "base_peak_lr": 0.003,
            "seed": 6200,
            "host": "vivace",
            "priority": 4 + idx,
        }
        cfg = make_config(base, name, 768, end_step, port)
        (CFG_DIR / f"{name}.yml").write_text(yaml.safe_dump(cfg, sort_keys=True))
        port += 1

    (OUT_DIR / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} configs and cases.json for {STUDY}")


if __name__ == "__main__":
    main()
