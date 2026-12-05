"""Generate isolated Savanna YAML configs (unique master_port per job) for posttrain-completep-12l-w1024-v1."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "posttrain-completep-12l-w1024-v1"
SRC_CFG = ROOT / "configs/gtdb-completep-12l-2b-v1/L12-w1024-d2000m.yml"
CFG_DIR = ROOT / "configs" / STUDY

JOBS = [
    ("stage1_bon_seq", 34101, 1),
    ("stage1_topp095", 34102, 1),
    ("stage1_temp09", 34103, 1),
    ("stage1_bon_chunk_full", 34104, 1),
    ("stage2_dpo_full", 34105, 4),
    ("stage2_dpo_gc_only", 34106, 4),
    ("stage3_grpo_full", 34107, 4),
    ("stage4_eval_dpo_full", 34108, 1),
    ("stage4_eval_dpo_gc_only", 34109, 1),
    ("stage4_eval_grpo_full", 34110, 1),
]


def main() -> None:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    tmpl = SRC_CFG.read_text()
    for name, port, gas in JOBS:
        txt = tmpl
        subs = [
            (r"^master_port:\s*\d+$", f"master_port: {port}"),
            (r"^log-dir:\s*.*$", f"log-dir: ../../logs/{STUDY}/{name}"),
            (r"^save:\s*.*$", "save: null"),
            (r"^train-iters:\s*\d+$", "train-iters: 1000"),
            (r"^lr-decay-iters:\s*\d+$", "lr-decay-iters: 1000"),
            (r"^gradient_accumulation_steps:\s*\d+$", f"gradient_accumulation_steps: {gas}"),
        ]
        for pat, rep in subs:
            txt, n = re.subn(pat, rep, txt, flags=re.M)
            assert n == 1, (name, pat, n)
        (CFG_DIR / f"{name}.yml").write_text(txt)
    print(f"Wrote {len(JOBS)} isolated post-training configs to {CFG_DIR}")


if __name__ == "__main__":
    main()
