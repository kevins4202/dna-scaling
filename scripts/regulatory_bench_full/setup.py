"""Generate frozen evaluation configs and manifest for regulatory-bench-full-v1."""
from pathlib import Path
import json
import yaml

ROOT = Path(__file__).resolve().parents[2]
STUDY = "regulatory-bench-full-v1"
CFG_DIR = ROOT / "configs" / STUDY
OUT_DIR = ROOT / "reports" / STUDY
TEMPLATE_YML = ROOT / "configs/gtdb-official-mup-grid-v1/w512-d1000m.yml"

PARAMS = {
    224: 5_223_358,
    320: 10_411_060,
    384: 14_852_568,
    448: 20_080_508,
    512: 26_094_880,
    768: 58_016_688,
    1024: 102_521_408,
}

# (model_id, width, source_study, cell_name, step, schedule, nominal_tokens, priority)
NEW_MODELS = [
    ("w512-d2000m", 512, "gtdb-official-mup-ext-v1", "w512-d2000m", 61035, "cosine", 2_000_000_000, 1),
    ("w512-d1000m", 512, "gtdb-official-mup-grid-v1", "w512-d1000m", 30517, "cosine", 1_000_000_000, 2),
    ("w768-d1000m", 768, "gtdb-official-mup-ext-v1", "w768-wsd-d1000m", 30517, "wsd", 1_000_000_000, 3),
    ("w224-d2000m", 224, "gtdb-official-mup-ext-v1", "w224-d2000m", 61035, "cosine", 2_000_000_000, 4),
    ("w224-d1000m", 224, "gtdb-official-mup-grid-v1", "w224-d1000m", 30517, "cosine", 1_000_000_000, 5),
    ("w320-d1000m", 320, "gtdb-official-mup-grid-v1", "w320-d1000m", 30517, "cosine", 1_000_000_000, 6),
    ("w384-d1000m", 384, "gtdb-official-mup-grid-v1", "w384-d1000m", 30517, "cosine", 1_000_000_000, 7),
    ("w448-d1000m", 448, "gtdb-official-mup-grid-v1", "w448-d1000m", 30517, "cosine", 1_000_000_000, 8),
    ("w1024-d50m", 1024, "gtdb-official-mup-w1024-v1", "w1024-wsd-d50m", 1525, "wsd", 50_000_000, 9),
    ("w1024-d100m", 1024, "gtdb-official-mup-w1024-v1", "w1024-wsd-d100m", 3051, "wsd", 100_000_000, 10),
    ("w1024-d250m", 1024, "gtdb-official-mup-w1024-v1", "w1024-wsd-d250m", 7629, "wsd", 250_000_000, 11),
    ("w1024-d500m", 1024, "gtdb-official-mup-w1024-v1", "w1024-wsd-d500m", 15258, "wsd", 500_000_000, 12),
    ("w1024-d1000m", 1024, "gtdb-official-mup-w1024-v1", "w1024-wsd-d1000m", 30517, "wsd", 1_000_000_000, 13),
    ("w768-d2000m", 768, "gtdb-official-mup-ext-v1", "w768-wsd-d2000m", 61035, "wsd", 2_000_000_000, 14),
    ("w1024-d2000m", 1024, "gtdb-official-mup-w1024-v1", "w1024-wsd-d2000m", 61035, "wsd", 2_000_000_000, 15),
]

REUSED_MODELS = {
    "w224-d100m": {
        "width": 224,
        "parameters": PARAMS[224],
        "schedule": "cosine",
        "nominal_tokens": 100_000_000,
        "step": 3051,
        "actual_targets": 3051 * 32768,
        "reuse_dir": "reports/regulatory-bench-v1/w224",
        "reuse_protocol": "reports/regulatory-bench-v1/protocol-v3.json",
    },
    "w512-d100m": {
        "width": 512,
        "parameters": PARAMS[512],
        "schedule": "cosine",
        "nominal_tokens": 100_000_000,
        "step": 3051,
        "actual_targets": 3051 * 32768,
        "reuse_dir": "reports/regulatory-bench-v1/w512",
        "reuse_protocol": "reports/regulatory-bench-v1/protocol-v3.json",
    },
    "w512-d500m": {
        "width": 512,
        "parameters": PARAMS[512],
        "schedule": "cosine",
        "nominal_tokens": 500_000_000,
        "step": 15258,
        "actual_targets": 15258 * 32768,
        "reuse_dir": "reports/regulatory-bench-500m-v1/w512",
        "reuse_protocol": "reports/regulatory-bench-500m-v1/protocol.json",
    },
}


def make_cfg(base: dict, model_id: str, width: int, port: int) -> dict:
    c = dict(base)
    c["hidden_size"] = width
    c["num_attention_heads"] = width // 32
    c["num_groups_hyena"] = width
    c["num_groups_hyena_medium"] = width // 16
    c["num_groups_hyena_mlp"] = width // 16
    c["num_groups_hyena_short"] = width // 16
    c["train-iters"] = 1
    c["lr-decay-iters"] = 1
    c["master_port"] = port
    c["load"] = None
    c["save"] = None
    c["log-dir"] = f"../../logs/{STUDY}/{model_id}"
    return c


def main() -> None:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(TEMPLATE_YML.read_text())

    models = {}
    port = 32401
    for mid, w, src_study, cell, step, sched, nom_tok, prio in NEW_MODELS:
        models[mid] = {
            "width": w,
            "parameters": PARAMS[w],
            "source_study": src_study,
            "source_cell": cell,
            "schedule": sched,
            "nominal_tokens": nom_tok,
            "step": step,
            "actual_targets": step * 32768,
            "priority": prio,
            "family_shapes": "reports/gtdb-official-mup-grid-v1/family-shapes.json",
            "checkpoint_dir": f"checkpoints/{src_study}/w{w}/{cell}",
            "checkpoint_receipt": f"reports/{src_study}/w{w}/{cell}/step{step}-checkpoint.json",
            "validation_endpoint": f"reports/{src_study}/w{w}/{cell}/eval-step{step}-validation.json",
            "source_complete": f"reports/{src_study}/w{w}/{cell}/complete.json",
            "config_path": f"configs/{STUDY}/{mid}.yml",
        }
        (CFG_DIR / f"{mid}.yml").write_text(yaml.safe_dump(make_cfg(base, mid, w, port), sort_keys=True))
        port += 1

    manifest = {
        "study": STUDY,
        "scoring": {
            "primary_score": "mean next-base log probability over positions 2..L; no BOS/EOS; fixed 4096 right-padding byte 1; batch 1; BF16 weights; reference_fft; FP32 CE; FP64 accumulation",
            "eos_token_id": None,
            "batch_size": 1,
            "validation_replay_windows": 8,
            "validation_replay_limit": 1e-6,
        },
        "reused_models": REUSED_MODELS,
        "models": models,
    }
    (OUT_DIR / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(models)} configs and models.json for {STUDY}")


if __name__ == "__main__":
    main()
