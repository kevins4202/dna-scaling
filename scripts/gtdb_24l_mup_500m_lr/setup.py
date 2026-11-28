"""Generate configs and cases.json for gtdb-24l-mup-500m-lr-v1 (24L w256 500M-token LR diagnostic on allegro)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-24l-mup-500m-lr-v1"
CFG_DIR = ROOT / "configs" / STUDY
OUT_DIR = ROOT / "reports" / STUDY
TEMPLATE_YML = ROOT / "configs/gtdb-100m-v1/100m-lr1e-3.yml"

WIDTH = 256
STEPS = 15258
WARMUP = 153
NOMINAL = 500_000_000

LR_SPECS = [
    ("w256-lr15e4", 0.0015, 1, 32971),
    ("w256-lr25e4", 0.0025, 2, 32972),
    ("w256-lr1e3", 0.0010, 3, 32973),
]


def fmt_float(x: float) -> str:
    s = f"{x:.10f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    return s


def make_config(template: str, name: str, lr: float, port: int) -> str:
    lr_s = fmt_float(lr)
    min_lr_s = fmt_float(lr * 0.1)
    subs = [
        (r"^hidden_size:\s*\d+$", f"hidden_size: {WIDTH}"),
        (r"^num_attention_heads:\s*\d+$", f"num_attention_heads: {WIDTH // 32}"),
        (r"^num_groups_hyena:\s*\d+$", f"num_groups_hyena: {WIDTH}"),
        (r"^num_groups_hyena_medium:\s*\d+$", f"num_groups_hyena_medium: {WIDTH // 16}"),
        (r"^num_groups_hyena_mlp:\s*\d+$", f"num_groups_hyena_mlp: {WIDTH // 16}"),
        (r"^num_groups_hyena_short:\s*\d+$", f"num_groups_hyena_short: {WIDTH // 16}"),
        (r"^train-iters:\s*\d+$", f"train-iters: {STEPS}"),
        (r"^lr-decay-iters:\s*\d+$", f"lr-decay-iters: {STEPS}"),
        (r"^min_lr:\s*.*$", f"min_lr: {min_lr_s}"),
        (r"^    lr:\s*.*$", f"    lr: {lr_s}"),
        (r"^master_port:\s*\d+$", f"master_port: {port}"),
        (r"^save:\s*.*$", f"save: ../../checkpoints/{STUDY}/{name}"),
        (r"^log-dir:\s*.*$", f"log-dir: ../../logs/{STUDY}/{name}"),
        (r"^checkpoint-factor:\s*\d+$", "checkpoint-factor: 500"),
    ]
    out = template
    for pat, rep in subs:
        out, n = re.subn(pat, rep, out, flags=re.M)
        assert n == 1, (name, pat, n)

    extra_lines = [
        f"lr: {lr_s}",
        "use_mup: true",
        "coord_check: false",
        "base_shapes_file: null",
        "save_base_shapes: false",
    ]
    for line in extra_lines:
        key = line.split(":")[0]
        if re.search(rf"^{re.escape(key)}:", out, flags=re.M):
            out, n = re.subn(rf"^{re.escape(key)}:.*$", line, out, flags=re.M)
            assert n == 1, (name, key, n)
        else:
            out = out.rstrip() + "\n" + line + "\n"
    return out


def main() -> None:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE_YML.read_text()

    cases = {}
    for name, lr, priority, port in LR_SPECS:
        cases[name] = {
            "layers": 24,
            "width": WIDTH,
            "schedule": "cosine",
            "nominal_targets": NOMINAL,
            "start_step": 0,
            "steps": STEPS,
            "actual_targets": STEPS * 32768,
            "warmup_steps": WARMUP,
            "base_peak_lr": lr,
            "seed": 6200,
            "host": "allegro",
            "priority": priority,
            "master_port": port,
            "source_family_shapes": "reports/gtdb-24l-mup-2b-v1/w256/family-shapes.json",
            "source_canonical_zero": "reports/gtdb-24l-mup-2b-v1/w256/canonical-zero.json",
        }
        (CFG_DIR / f"{name}.yml").write_text(make_config(template, name, lr, port))

    (OUT_DIR / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} configs for {STUDY}")


if __name__ == "__main__":
    main()
