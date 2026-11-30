"""Generate configs and cases.json for Phase 1 CompleteP base LR sweep (12L w224 @ 250M tokens)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-completep-p1-lr-v1"
CFG_DIR = ROOT / "configs" / STUDY
OUT_DIR = ROOT / "reports" / STUDY
TEMPLATE_12L = ROOT / "configs/gtdb-official-mup-grid-v1/w224-d250m.yml"

LAYERS = 12
WIDTH = 224
STEPS = 7629
WARMUP = 76
NOMINAL = 250_000_000

LR_SPECS = [
    ("L12-w224-lr3e-3", 0.003, 1, 33101),
    ("L12-w224-lr5e-3", 0.005, 2, 33102),
    ("L12-w224-lr2e-3", 0.002, 3, 33103),
    ("L12-w224-lr8e-3", 0.008, 4, 33104),
    ("L12-w224-lr1e-3", 0.001, 5, 33105),
]


def fmt_float(x: float) -> str:
    s = f"{x:.10f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    return s


def make_config(template: str, study: str, tag: str, layers: int, width: int, steps: int, lr: float, port: int) -> str:
    assert width % 32 == 0 and width % 16 == 0
    lr_s = fmt_float(lr)
    min_lr_s = fmt_float(lr * 0.1)
    lw = f"L{layers}-w{width}"
    subs = [
        (r"^hidden_size:\s*\d+$", f"hidden_size: {width}"),
        (r"^num_attention_heads:\s*\d+$", f"num_attention_heads: {width // 32}"),
        (r"^num_groups_hyena:\s*\d+$", f"num_groups_hyena: {width}"),
        (r"^num_groups_hyena_medium:\s*\d+$", f"num_groups_hyena_medium: {width // 16}"),
        (r"^num_groups_hyena_mlp:\s*\d+$", f"num_groups_hyena_mlp: {width // 16}"),
        (r"^num_groups_hyena_short:\s*\d+$", f"num_groups_hyena_short: {width // 16}"),
        (r"^train-iters:\s*\d+$", f"train-iters: {steps}"),
        (r"^lr-decay-iters:\s*\d+$", f"lr-decay-iters: {steps}"),
        (r"^min_lr:\s*.*$", f"min_lr: {min_lr_s}"),
        (r"^    lr:\s*.*$", f"    lr: {lr_s}"),
        (r"^lr:\s*.*$", f"lr: {lr_s}"),
        (r"^master_port:\s*\d+$", f"master_port: {port}"),
        (r"^save:\s*.*$", f"save: ../../checkpoints/{study}/{lw}/{tag}"),
        (r"^log-dir:\s*.*$", f"log-dir: ../../logs/{study}/{lw}/{tag}"),
        (r"^checkpoint-factor:\s*\d+$", "checkpoint-factor: 250"),
    ]
    out = template
    for pat, rep in subs:
        out, n = re.subn(pat, rep, out, flags=re.M)
        assert n == 1, (tag, pat, n)
    for line in ["use_mup: true", "coord_check: false", "base_shapes_file: null", "save_base_shapes: false"]:
        key = line.split(":")[0]
        if re.search(rf"^{re.escape(key)}:", out, flags=re.M):
            out, n = re.subn(rf"^{re.escape(key)}:.*$", line, out, flags=re.M)
            assert n == 1, (tag, key, n)
        else:
            out = out.rstrip() + "\n" + line + "\n"
    return out


def main() -> None:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE_12L.read_text()

    cases: dict[str, dict] = {}
    for name, lr, priority, port in LR_SPECS:
        cases[name] = {
            "layers": LAYERS,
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
        (CFG_DIR / f"{name}.yml").write_text(make_config(template, STUDY, name, LAYERS, WIDTH, STEPS, lr, port))

    (CFG_DIR / "capture-L12-w224.yml").write_text(
        make_config(template, STUDY, "canonical-zero", LAYERS, WIDTH, STEPS, 0.003, 33199)
    )
    (OUT_DIR / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} Phase 1 CompleteP configs for {STUDY}")


if __name__ == "__main__":
    main()
