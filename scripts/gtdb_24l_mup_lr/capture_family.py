"""Capture actual 24L official-muP family-shapes.json (w160 base / w320 delta) and canonical-zero step-0 checkpoint."""
import contextlib
import hashlib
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

STUDY = "gtdb-24l-mup-5m-lr-v1"
OUT = ROOT / "reports" / STUDY
WDIR = OUT / "w160"
CKPT = ROOT / "checkpoints" / STUDY / "w160"
sha = ref.sha
write = ref.write


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    WDIR.mkdir(parents=True, exist_ok=True)
    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    assert c.num_layers == 24 and c.hidden_size == 160 and c.use_mup and c.seed == 6200
    c.load = None
    initialize_megatron(global_config=c)
    torch.set_num_threads(4)

    family_path = OUT / "family-shapes.json"
    if family_path.exists():
        family = json.loads(family_path.read_text())
    else:
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            family = adapter.capture_family(training.get_model, c)
        write(family_path, family)
        write(WDIR / "family-shapes.json", family)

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
        assert actual_count == family["base_parameter_count"], (actual_count, family["base_parameter_count"])
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            save_ds_checkpoint(0, engine, c)
        files = list((folder / "global_step0").glob("*.pt"))
        assert len(files) >= 2
        write(
            zero_path,
            {
                "optimizer_updates": 0,
                "layers": 24,
                "width": 160,
                "parameter_count": actual_count,
                "parameter_buffer_sha256": ref.helpers.parameter_digest(engine.module),
                "fp32_masters_sha256": ref.master_digest(engine),
                "checkpoint_dir": str(folder.relative_to(ROOT)),
                "files_sha256": {str(f.relative_to(ROOT)): sha(f) for f in files},
            },
        )
        print(
            "CAPTURED_24L_FAMILY_AND_ZERO",
            family["base_parameter_count"],
            family["delta_parameter_count"],
            flush=True,
        )
    else:
        print("ALREADY_CAPTURED_24L", family["base_parameter_count"], family["delta_parameter_count"], flush=True)

    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
