"""Generate configs and cases.json for gtdb-official-mup-2b-mid-v1 (w320, w384, w448 at 2B pure cosine)."""
from pathlib import Path
import json
import re
import shutil

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-official-mup-2b-mid-v1"
CFG_DIR = ROOT / "configs" / STUDY
OUT_DIR = ROOT / "reports" / STUDY
TEMPLATE_YML = ROOT / "configs/gtdb-official-mup-grid-v1/w512-d1000m.yml"
FAMILY_SRC_CANDIDATES = [
    ROOT / "reports/gtdb-official-mup-grid-v1/family-shapes.json",
    ROOT / "reports/archive/gtdb-official-mup-grid-v1/family-shapes.json",
]

SPECS = [
    (448, 20_080_508, 1, 32751),
    (384, 14_852_568, 2, 32752),
    (320, 10_411_060, 3, 32753),
]

STEPS = 61035
WARMUP = 610
NOMINAL = 2_000_000_000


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
    family_src = next(p for p in FAMILY_SRC_CANDIDATES if p.exists())
    shutil.copyfile(family_src, OUT_DIR / "family-shapes.json")

    template = TEMPLATE_YML.read_text()
    cases: dict[str, dict] = {}
    for width, params, priority, port in SPECS:
        name = f"w{width}-d2000m"
        cases[name] = {
            "width": width,
            "parameters": params,
            "schedule": "cosine",
            "nominal_targets": NOMINAL,
            "start_step": 0,
            "steps": STEPS,
            "actual_targets": STEPS * 32768,
            "warmup_steps": WARMUP,
            "base_peak_lr": 0.003,
            "seed": 6200,
            "host": "vivace",
            "priority": priority,
        }
        (CFG_DIR / f"{name}.yml").write_text(make_config(template, name, width, STEPS, port))

    (OUT_DIR / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} pure-cosine 2B configs and cases.json for {STUDY}")


if __name__ == "__main__":
    main()
