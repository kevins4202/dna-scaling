"""Generate configs and cases.json for gtdb-official-mup-cos-v1 (12 pure-cosine cells for w768 & w1024, LPT order)."""
from pathlib import Path
import json
import re
import shutil

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-official-mup-cos-v1"
CFG_DIR = ROOT / "configs" / STUDY
OUT_DIR = ROOT / "reports" / STUDY
TEMPLATE_YML = ROOT / "configs/gtdb-official-mup-grid-v1/w512-d1000m.yml"
FAMILY_SRC = ROOT / "reports/gtdb-official-mup-grid-v1/family-shapes.json"

PARAMS_BY_WIDTH = {
    768: 58_016_688,
    1024: 102_521_408,
}

# Exact same budgets, steps, and 1% warmups as gtdb-official-mup-grid-v1 + 2B anchors
BUDGETS = [
    ("d2000m", 2_000_000_000, 61035, 610),
    ("d1000m", 1_000_000_000, 30517, 305),
    ("d500m", 500_000_000, 15258, 153),
    ("d250m", 250_000_000, 7629, 76),
    ("d100m", 100_000_000, 3051, 31),
    ("d50m", 50_000_000, 1525, 15),
]


def make_config(template: str, name: str, width: int, steps: int, port: int) -> str:
    assert width % 32 == 0 and width % 16 == 0
    subs = [
        (r"^hidden_size:\s*\d+$", f"hidden_size: {width}"),
        (r"^num_attention_heads:\s*\d+$", f"num_attention_heads: {width // 32}"),
        (r"^num_groups_hyena:\s*\d+$", f"num_groups_hyena: {width}"),
        (r"^num_groups_hyena_medium:\s*\d+$", f"num_groups_hyena_medium: {width // 16}"),
        (r"^num_groups_hyena_mlp:\s*\d+$", f"num_groups_hyena_mlp: {width // 16}"),
        (r"^num_groups_hyena_short:\s*\d+$", f"num_groups_hyena_short: {width // 16}"),
        (r"^train-iters:\s*\d+$", f"train-iters: {steps}"),
        (r"^lr-decay-iters:\s*\d+$", f"lr-decay-iters: {steps}"),
        (r"^master_port:\s*\d+$", f"master_port: {port}"),
        (r"^save:\s*.*$", f"save: ../../checkpoints/{STUDY}/w{width}/{name}"),
        (r"^log-dir:\s*.*$", f"log-dir: ../../logs/{STUDY}/w{width}/{name}"),
    ]
    out = template
    for pat, rep in subs:
        out, n = re.subn(pat, rep, out, flags=re.M)
        assert n == 1, (name, pat, n)
    return out


def main() -> None:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FAMILY_SRC, OUT_DIR / "family-shapes.json")

    template = TEMPLATE_YML.read_text()
    cases: dict[str, dict] = {}
    port = 32601
    priority = 1

    # Longest-Processing-Time-First order: at each budget, w1024 first then w768
    for tag, nominal, steps, warmup in BUDGETS:
        for width in (1024, 768):
            name = f"w{width}-{tag}"
            cases[name] = {
                "width": width,
                "parameters": PARAMS_BY_WIDTH[width],
                "schedule": "cosine",
                "nominal_targets": nominal,
                "start_step": 0,
                "steps": steps,
                "actual_targets": steps * 32768,
                "warmup_steps": warmup,
                "base_peak_lr": 0.003,
                "seed": 6200,
                "host": "vivace",
                "priority": priority,
            }
            (CFG_DIR / f"{name}.yml").write_text(make_config(template, name, width, steps, port))
            port += 1
            priority += 1

    (OUT_DIR / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} pure-cosine configs and cases.json for {STUDY}")


if __name__ == "__main__":
    main()
