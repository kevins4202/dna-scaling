"""Capture family-shapes and audited step-0 canonical-zero checkpoint for any (layers, width)."""
import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import adapter
import torch
from savanna.arguments import GlobalConfig
from savanna.checkpointing import save_ds_checkpoint
from savanna.initialize import initialize_megatron
import savanna.training as training

spec = importlib.util.spec_from_file_location("gtdb_reference", ROOT / "scripts/gtdb_250m/run.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

STUDY = os.environ["COMPLETEP_STUDY"]
LAYERS = int(os.environ["CAPTURE_LAYERS"])
WIDTH = int(os.environ["CAPTURE_WIDTH"])
OUT = ROOT / "reports" / STUDY
LW = f"L{LAYERS}-w{WIDTH}"
WDIR = OUT / LW
CKPT = ROOT / "checkpoints" / STUDY / LW
sha = ref.sha
write = ref.write


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    WDIR.mkdir(parents=True, exist_ok=True)
    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    assert int(c.num_layers) == LAYERS and int(c.hidden_size) == WIDTH and c.use_mup and int(c.seed) == 6200
    c.load = None
    initialize_megatron(global_config=c)
    torch.set_num_threads(4)

    family_path = OUT / f"family-shapes-L{LAYERS}.json"
    if not family_path.exists():
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            family = adapter.capture_family(training.get_model, c)
        write(family_path, family)
        print(f"CAPTURED_COMPLETEP_FAMILY_L{LAYERS}", family["base_parameter_count"], flush=True)
    else:
        family = json.loads(family_path.read_text())
        assert family["schema"] == "completep-hyena-bucket1-v1" and int(family["layers"]) == LAYERS

    zero_path = WDIR / "canonical-zero.json"
    if not zero_path.exists():
        folder = CKPT / "canonical-zero"
        folder.mkdir(parents=True, exist_ok=True)
        c.save = str(folder)
        setup = adapter.install(family)
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            engine, optimizer, _ = setup(global_config=c, use_cache=False, iteration=0)
        engine.lr_scheduler = None
        actual_count = sum(p.numel() for p in engine.module.parameters())
        expected_mult = 224.0 / float(WIDTH)
        by_name = {g["name"]: g for g in engine.optimizer.param_groups}
        assert abs(by_name["hidden_matrix"]["mup_lr_multiplier"] - expected_mult) < 1e-12
        assert abs(by_name["hyena_filter"]["mup_lr_multiplier"] - expected_mult) < 1e-12
        assert abs(by_name["hyena_filter"]["weight_decay"]) < 1e-12
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            save_ds_checkpoint(0, engine, c)
        files = list((folder / "global_step0").glob("*.pt"))
        assert len(files) >= 2
        write(
            zero_path,
            {
                "optimizer_updates": 0,
                "layers": LAYERS,
                "width": WIDTH,
                "base_layers": adapter.BASE_LAYERS,
                "base_width": adapter.BASE_WIDTH,
                "depth_alpha": adapter.DEPTH_ALPHA,
                "parameter_count": actual_count,
                "parameter_buffer_sha256": ref.helpers.parameter_digest(engine.module),
                "fp32_masters_sha256": ref.master_digest(engine),
                "checkpoint_dir": str(folder.relative_to(ROOT)),
                "files_sha256": {str(f.relative_to(ROOT)): sha(f) for f in files},
            },
        )
        print(f"CAPTURED_COMPLETEP_{LW}_ZERO", actual_count, flush=True)
    else:
        print(f"ALREADY_CAPTURED_COMPLETEP_{LW}_ZERO", json.loads(zero_path.read_text())["parameter_count"], flush=True)

    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
