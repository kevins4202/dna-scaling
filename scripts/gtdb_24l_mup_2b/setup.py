"""Generate configs and cases.json for gtdb-24l-mup-2b-v1 (7 matched 24L official-muP widths 5.4M..97.4M at 2B tokens)."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-24l-mup-2b-v1"
CFG_DIR = ROOT / "configs" / STUDY
OUT_DIR = ROOT / "reports" / STUDY
TEMPLATE_YML = ROOT / "configs/gtdb-100m-v1/100m-lr1e-3.yml"

STEPS = 61035
WARMUP = 610
NOMINAL = 2_000_000_000

# LPT order (largest first) across 7 widths matching our 12L 5M..100M ladder
# Fastest makespan split: 4 largest on vivace H100s (0,1,2,4), 3 smallest on allegro A6000s (0,1,2)
WIDTH_SPECS = [
    (704, "vivace", 1, 32901),
    (544, "vivace", 2, 32902),
    (352, "vivace", 3, 32903),
    (320, "vivace", 4, 32904),
    (256, "allegro", 5, 32905),
    (224, "allegro", 6, 32906),
    (160, "allegro", 7, 32907),
]


def fmt_float(x: float) -> str:
    s = f"{x:.10f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    return s


def make_config(template: str, name: str, width: int, lr: float, port: int) -> str:
    assert width % 32 == 0 and width % 16 == 0
    lr_s = fmt_float(lr)
    min_lr_s = fmt_float(lr * 0.1)
    subs = [
        (r"^hidden_size:\s*\d+$", f"hidden_size: {width}"),
        (r"^num_attention_heads:\s*\d+$", f"num_attention_heads: {width // 32}"),
        (r"^num_groups_hyena:\s*\d+$", f"num_groups_hyena: {width}"),
        (r"^num_groups_hyena_medium:\s*\d+$", f"num_groups_hyena_medium: {width // 16}"),
        (r"^num_groups_hyena_mlp:\s*\d+$", f"num_groups_hyena_mlp: {width // 16}"),
        (r"^num_groups_hyena_short:\s*\d+$", f"num_groups_hyena_short: {width // 16}"),
        (r"^train-iters:\s*\d+$", f"train-iters: {STEPS}"),
        (r"^lr-decay-iters:\s*\d+$", f"lr-decay-iters: {STEPS}"),
        (r"^min_lr:\s*.*$", f"min_lr: {min_lr_s}"),
        (r"^    lr:\s*.*$", f"    lr: {lr_s}"),
        (r"^master_port:\s*\d+$", f"master_port: {port}"),
        (r"^save:\s*.*$", f"save: ../../checkpoints/{STUDY}/w{width}/{name}"),
        (r"^log-dir:\s*.*$", f"log-dir: ../../logs/{STUDY}/w{width}/{name}"),
        (r"^checkpoint-factor:\s*\d+$", "checkpoint-factor: 250"),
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-lr", type=float, default=0.005)
    args = parser.parse_args()
    lr = args.base_lr

    CFG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE_YML.read_text()

    cases: dict[str, dict] = {}
    for idx, (width, host, priority, port) in enumerate(WIDTH_SPECS):
        name = f"w{width}-d2000m"
        cases[name] = {
            "layers": 24,
            "width": width,
            "schedule": "cosine",
            "nominal_targets": NOMINAL,
            "start_step": 0,
            "steps": STEPS,
            "actual_targets": STEPS * 32768,
            "warmup_steps": WARMUP,
            "base_peak_lr": lr,
            "seed": 6200,
            "host": host,
            "priority": priority,
            "master_port": port,
        }
        (CFG_DIR / f"{name}.yml").write_text(make_config(template, name, width, lr, port))
        if width not in (160, 352):
            (CFG_DIR / f"capture-w{width}.yml").write_text(make_config(template, "canonical-zero", width, lr, 32910 + idx))

    (OUT_DIR / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} 24L 2B configs (base_lr={lr}) for {STUDY}")


if __name__ == "__main__":
    main()
