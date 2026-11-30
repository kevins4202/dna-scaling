"""Generate 4-LR SP configs for 12L w512 (26.1M) @ 250M tokens (gtdb-12l-sp-w512-v1)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-12l-sp-w512-v1"
CFG_DIR = ROOT / "configs" / STUDY
OUT_DIR = ROOT / "reports" / STUDY
TEMPLATE_12L = ROOT / "configs/gtdb-official-mup-grid-v1/w224-d250m.yml"

LAYERS = 12
WIDTH = 512
STEPS = 7629
WARMUP = 76
NOMINAL = 250_000_000

LR_SPECS = [
    ("L12-w512-sp-lr1e-3", 0.001, 3, 33601),
    ("L12-w512-sp-lr2e-3", 0.002, 5, 33602),
    ("L12-w512-sp-lr3e-3", 0.003, 6, 33603),
    ("L12-w512-sp-lr5e-3", 0.005, 7, 33604),
]


def fmt_float(x: float) -> str:
    s = f"{x:.10f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def make_sp_config(template: str, tag: str, lr: float, port: int) -> str:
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
        (r"^lr:\s*.*$", f"lr: {lr_s}"),
        (r"^master_port:\s*\d+$", f"master_port: {port}"),
        (r"^save:\s*.*$", f"save: ../../checkpoints/{STUDY}/{tag}"),
        (r"^log-dir:\s*.*$", f"log-dir: ../../logs/{STUDY}/{tag}"),
        (r"^checkpoint-factor:\s*\d+$", "checkpoint-factor: 250"),
        (r"^use_mup:\s*.*$", "use_mup: false"),
    ]
    out = template
    for pat, rep in subs:
        out, n = re.subn(pat, rep, out, flags=re.M)
        assert n == 1, (tag, pat, n)
    return out


def main() -> None:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmpl = TEMPLATE_12L.read_text()
    cases = {}
    for name, lr, gpu, port in LR_SPECS:
        cases[name] = {
            "layers": LAYERS,
            "width": WIDTH,
            "parameterization": "SP",
            "schedule": "cosine",
            "nominal_targets": NOMINAL,
            "steps": STEPS,
            "actual_targets": STEPS * 32768,
            "warmup_steps": WARMUP,
            "peak_lr": lr,
            "seed": 6200,
            "gpu": gpu,
            "master_port": port,
        }
        (CFG_DIR / f"{name}.yml").write_text(make_sp_config(tmpl, name, lr, port))
    (OUT_DIR / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} 12L SP w512 @ 250M configs for {STUDY}")


if __name__ == "__main__":
    main()
