"""Generate configs and cases.json for gtdb-24l-mup-lr-transfer-v1 (24L w160 upper bracket + w352 width transfer)."""
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-24l-mup-lr-transfer-v1"
CFG_DIR = ROOT / "configs" / STUDY
OUT_DIR = ROOT / "reports" / STUDY
TEMPLATE_YML = ROOT / "configs/gtdb-100m-v1/100m-lr1e-3.yml"

STEPS = 3051
WARMUP = 31
NOMINAL = 100_000_000

# Wave 1 (priority 1-4) runs immediately across GPUs 0,1,2,4; Wave 2 (5-6) completes 4-point w352 curve
SPECS = [
    ("w160-lr7e3", 160, 0.007, 1, 32821),
    ("w160-lr1e2", 160, 0.010, 2, 32822),
    ("w352-lr3e3", 352, 0.003, 3, 32823),
    ("w352-lr5e3", 352, 0.005, 4, 32824),
    ("w352-lr7e3", 352, 0.007, 5, 32825),
    ("w352-lr1e3", 352, 0.001, 6, 32826),
]


def fmt_float(x: float) -> str:
    """Plain decimal YAML float (never scientific notation without decimal point)."""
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
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE_YML.read_text()

    (CFG_DIR / "capture-w352.yml").write_text(make_config(template, "canonical-zero", 352, 0.003, 32820))

    cases: dict[str, dict] = {}
    for name, width, lr, priority, port in SPECS:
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
            "host": "vivace",
            "priority": priority,
            "master_port": port,
        }
        (CFG_DIR / f"{name}.yml").write_text(make_config(template, name, width, lr, port))

    (OUT_DIR / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} 24L LR-transfer configs + capture-w352.yml for {STUDY}")


if __name__ == "__main__":
    main()
