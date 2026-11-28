"""Capture audited step-0 canonical-zero checkpoint for a single 24L width using existing 24L family-shapes.json."""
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

spec = importlib.util.spec_from_file_location("gtdb_reference", ROOT / "scripts/gtdb_250m/run.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

STUDY = "gtdb-24l-mup-2b-v1"
WIDTH = int(os.environ["CAPTURE_WIDTH"])
OUT = ROOT / "reports" / STUDY
WDIR = OUT / f"w{WIDTH}"
CKPT = ROOT / "checkpoints" / STUDY / f"w{WIDTH}"
FAMILY_SRC = ROOT / "reports/gtdb-24l-mup-5m-lr-v1/family-shapes.json"
sha = ref.sha
write = ref.write


def main() -> None:
    WDIR.mkdir(parents=True, exist_ok=True)
    family = json.loads(FAMILY_SRC.read_text())
    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    assert c.num_layers == 24 and c.hidden_size == WIDTH and c.use_mup and c.seed == 6200
    c.load = None
    initialize_megatron(global_config=c)
    torch.set_num_threads(4)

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
        expected_mult = 160.0 / WIDTH
        assert any(abs(g["mup_lr_multiplier"] - expected_mult) < 1e-12 for g in engine.optimizer.param_groups)
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            save_ds_checkpoint(0, engine, c)
        files = list((folder / "global_step0").glob("*.pt"))
        assert len(files) >= 2
        write(
            zero_path,
            {
                "optimizer_updates": 0,
                "layers": 24,
                "width": WIDTH,
                "parameter_count": actual_count,
                "parameter_buffer_sha256": ref.helpers.parameter_digest(engine.module),
                "fp32_masters_sha256": ref.master_digest(engine),
                "checkpoint_dir": str(folder.relative_to(ROOT)),
                "files_sha256": {str(f.relative_to(ROOT)): sha(f) for f in files},
            },
        )
        print(f"CAPTURED_24L_W{WIDTH}_ZERO", actual_count, flush=True)
    else:
        print(f"ALREADY_CAPTURED_24L_W{WIDTH}_ZERO", json.loads(zero_path.read_text())["parameter_count"], flush=True)

    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
