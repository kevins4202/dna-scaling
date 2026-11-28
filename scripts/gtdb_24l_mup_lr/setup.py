"""Generate configs and cases.json for gtdb-24l-mup-5m-lr-v1 (24L w160 ~5.4M official-muP LR sweep at 100M tokens)."""
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-24l-mup-5m-lr-v1"
CFG_DIR = ROOT / "configs" / STUDY
OUT_DIR = ROOT / "reports" / STUDY
TEMPLATE_YML = ROOT / "configs/gtdb-100m-v1/100m-lr1e-3.yml"

WIDTH = 160
STEPS = 3051
WARMUP = 31
NOMINAL = 100_000_000

# Priority order: 1e-3 and 3e-3 first (highest likelihood), then 2e-3, then brackets 5e-4 and 5e-3
LR_SPECS = [
    ("w160-lr1e3", 0.001, 1, 32801),
    ("w160-lr3e3", 0.003, 2, 32802),
    ("w160-lr2e3", 0.002, 3, 32803),
    ("w160-lr5e4", 0.0005, 4, 32804),
    ("w160-lr5e3", 0.005, 5, 32805),
]


def make_config(template: str, name: str, lr: float, port: int) -> str:
    min_lr = lr * 0.1
    subs = [
        (r"^hidden_size:\s*\d+$", f"hidden_size: {WIDTH}"),
        (r"^num_attention_heads:\s*\d+$", f"num_attention_heads: {WIDTH // 32}"),
        (r"^num_groups_hyena:\s*\d+$", f"num_groups_hyena: {WIDTH}"),
        (r"^num_groups_hyena_medium:\s*\d+$", f"num_groups_hyena_medium: {WIDTH // 16}"),
        (r"^num_groups_hyena_mlp:\s*\d+$", f"num_groups_hyena_mlp: {WIDTH // 16}"),
        (r"^num_groups_hyena_short:\s*\d+$", f"num_groups_hyena_short: {WIDTH // 16}"),
        (r"^train-iters:\s*\d+$", f"train-iters: {STEPS}"),
        (r"^lr-decay-iters:\s*\d+$", f"lr-decay-iters: {STEPS}"),
        (r"^min_lr:\s*.*$", f"min_lr: {min_lr:.12g}"),
        (r"^    lr:\s*.*$", f"    lr: {lr:.12g}"),
        (r"^master_port:\s*\d+$", f"master_port: {port}"),
        (r"^save:\s*.*$", f"save: ../../checkpoints/{STUDY}/w{WIDTH}/{name}"),
        (r"^log-dir:\s*.*$", f"log-dir: ../../logs/{STUDY}/w{WIDTH}/{name}"),
        (r"^checkpoint-factor:\s*\d+$", "checkpoint-factor: 250"),
    ]
    out = template
    for pat, rep in subs:
        out, n = re.subn(pat, rep, out, flags=re.M)
        assert n == 1, (name, pat, n)

    # Ensure top-level lr, use_mup, coord_check, base_shapes_file, save_base_shapes are set identically to 12L official muP
    extra_lines = [
        f"lr: {lr:.12g}",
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

    # Capture config (port 32800) for family-shapes + canonical-zero capture
    (CFG_DIR / "capture-w160.yml").write_text(make_config(template, "canonical-zero", 0.001, 32800))

    cases: dict[str, dict] = {}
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
            "host": "vivace",
            "priority": priority,
            "master_port": port,
        }
        (CFG_DIR / f"{name}.yml").write_text(make_config(template, name, lr, port))

    (OUT_DIR / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} 24L w160 LR-sweep configs + capture config for {STUDY}")


if __name__ == "__main__":
    main()
