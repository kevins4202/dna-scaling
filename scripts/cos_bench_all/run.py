"""Frozen single-GPU evaluator for cos-bench-all-v1 (pure-cosine official-muP checkpoints).

Runs Benchmarks #2, #3, #4A, #4B on all 10 pure-cosine models, plus Benchmark #1 Regulatory
on the 8 new w768/w1024 pure-cosine checkpoints (skipping #1 on w224-d2000m and w512-d2000m
which already completed #1 in regulatory-bench-full-v1).
"""
import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/gtdb_mup_grid"))
import adapter
import torch
import wandb
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron

spec_ref = importlib.util.spec_from_file_location("reference", ROOT / "scripts/gtdb_250m/run.py")
ref = importlib.util.module_from_spec(spec_ref)
spec_ref.loader.exec_module(ref)

spec_bio = importlib.util.spec_from_file_location("bio_suite", ROOT / "scripts/bio_bench_suite/run.py")
bio = importlib.util.module_from_spec(spec_bio)
spec_bio.loader.exec_module(bio)

spec_d24 = importlib.util.spec_from_file_location("depth24_suite", ROOT / "scripts/depth_24l_bench/run.py")
d24 = importlib.util.module_from_spec(spec_d24)
spec_d24.loader.exec_module(d24)

STUDY = "cos-bench-all-v1"
BIO_DATA = ROOT / "data/bio-bench-suite-v1"
REG_DATA = ROOT / "data/regulatory-bench-full-v1"
OUT = ROOT / "reports" / STUDY
sha = ref.sha
read = ref.read
write = ref.write


def main() -> None:
    manifest = read(OUT / "models.json")
    mh = sha(OUT / "models.json")
    bio_manifest = read(BIO_DATA / "manifest.json")
    for fname, expected_h in bio_manifest["files_sha256"].items():
        assert sha(BIO_DATA / fname) == expected_h, fname
    assert sha(ROOT / "data/gtdb-100m-v1/validation.jsonl") == bio_manifest["source_validation_sha256"]
    assert sha(ROOT / "data/gtdb-100m-v1/test.jsonl") == bio_manifest["source_test_sha256"]

    model_id = os.environ["COS_BENCH_MODEL_ID"]
    item = manifest["models"][model_id]
    width = int(item["width"])
    step = int(item["step"])
    run_reg = bool(item["run_regulatory"])
    if run_reg:
        reg_manifest = read(REG_DATA / "manifest.json")
        assert sha(REG_DATA / "records.jsonl") == reg_manifest["records_sha256"]

    dest = OUT / model_id
    dest.mkdir(parents=True, exist_ok=True)
    assert not (dest / "complete.json").exists(), f"{model_id} already complete"

    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    assert c.hidden_size == width and c.seq_length == 4096 and c.num_layers == 12 and c.use_mup
    c.load = None
    c.save = None
    initialize_megatron(global_config=c)
    torch.set_num_threads(4)

    family = read(ROOT / item["family_shapes"])
    setup = adapter.install(family)
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        engine, optimizer, _ = setup(global_config=c, use_cache=False, iteration=0)

    def forbid(*a, **kw):
        raise RuntimeError("Frozen benchmark forbids optimizer updates")

    engine.step = forbid
    engine.optimizer.step = forbid

    actual_params = sum(p.numel() for p in engine.module.parameters())
    assert actual_params == int(item["parameters"]), (actual_params, item["parameters"])

    receipt = read(ROOT / item["checkpoint_receipt"])
    model_state_hashes = {}
    for f, h in receipt["files_sha256"].items():
        if f.endswith("model_states.pt"):
            assert sha(ROOT / f) == h, f
            model_state_hashes[f] = h
    assert model_state_hashes, "No model_states.pt verified"

    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        ckpt, client = engine.load_checkpoint(
            str(ROOT / item["checkpoint_dir"]),
            tag=f"global_step{step}",
            load_optimizer_states=False,
            load_lr_scheduler_states=False,
            load_module_strict=True,
        )
    assert ckpt and client["iteration"] == step, (ckpt, client.get("iteration"), step)
    engine.eval()
    before = ref.helpers.parameter_digest(engine.module)

    expected = read(ROOT / item["validation_endpoint"])["evaluation"]["records"][:8]
    panel8 = ref.rows(ROOT / "data/gtdb-100m-v1/validation.jsonl")[:8]
    replay = ref.frozen.evaluate(engine, panel8)
    engine.eval()
    diff = max(abs(a["nll_sum"] / a["tokens"] - b["nll_sum"] / b["tokens"]) for a, b in zip(expected, replay["records"]))
    assert diff <= 1e-6, ("Native checkpoint replay failed", model_id, diff)
    write(
        dest / "reload.json",
        {
            "model_id": model_id,
            "strict_module_reload": True,
            "optimizer_updates_forbidden": True,
            "validation_replay_windows": 8,
            "max_window_nll_difference": diff,
            "limit": 1e-6,
            "manifest_sha256": mh,
            "data_manifest_sha256": sha(BIO_DATA / "manifest.json"),
            "parameter_digest": before,
            "model_state_hashes": model_state_hashes,
        },
    )

    runid = hashlib.sha256((STUDY + "/" + model_id + "/" + mh).encode()).hexdigest()[:16]
    run = wandb.init(
        entity="ksong_",
        project="dna-scaling",
        id=runid,
        name=f"cos-bench-{model_id}",
        group=STUDY,
        job_type="frozen-cos-benchmark",
        resume="allow",
        config={
            "manifest_sha256": mh,
            "model_id": model_id,
            "layers": 12,
            "width": width,
            "parameters": actual_params,
            "parameterization": item["parameterization"],
            "schedule": item["schedule"],
            "source_study": item["source_study"],
            "training_targets": item["actual_targets"],
            "checkpoint_step": step,
            "run_regulatory": run_reg,
            "slices": item["slices"],
            "no_finetuning": True,
        },
        settings=wandb.Settings(disable_code=True, disable_git=True, console="off"),
    )
    write(dest / "wandb.json", {"url": run.url, "id": run.id, "manifest_sha256": mh})

    t_all = time.time()
    print(f"START {model_id} b2_coding_mutations", flush=True)
    b2 = bio.run_coding_mutations(engine, dest, mh)
    print(f"START {model_id} b3_codon_periodicity", flush=True)
    b3 = bio.run_periodicity(engine, dest, mh)
    print(f"START {model_id} b4a_gtdb_test_nll", flush=True)
    b4a = bio.run_gtdb_test_nll(engine, dest, mh)
    print(f"START {model_id} b4b_generation_structure", flush=True)
    b4b = bio.run_generation_structure(engine, dest, mh)

    b1 = None
    if run_reg:
        print(f"START {model_id} b1_regulatory", flush=True)
        b1 = d24.run_regulatory_scoring(engine, dest, mh, model_id, run)

    after = ref.helpers.parameter_digest(engine.module)
    assert before == after
    for f, h in model_state_hashes.items():
        assert sha(ROOT / f) == h, f

    summary_metrics = {
        "b2/auroc_syn3_vs_mis3": b2["aurocs"]["syn_pos3_vs_mis_pos3_total_lp"],
        "b2/auroc_syn3_vs_mis12": b2["aurocs"]["syn_pos3_vs_mis_pos12_total_lp"],
        "b2/auroc_syn3_vs_nonsense": b2["aurocs"]["syn_pos3_vs_nonsense_total_lp"],
        "b2/auroc_inframe3_vs_fs1_post_orf": b2["aurocs"]["inframe_3bp_vs_frameshift_1bp_post_orf_mean_lp"],
        "b3/wobble_excess_nll": b2["annotated_orf_codon_nll"]["wobble_excess_pos3_minus_mean12"],
        "b3/p3_excess_autocorr": b3["period3_excess_autocorr_mean"],
        "b3/p3_fft_snr_mean": b3["period3_fft_snr_mean"],
        "b4a/gtdb_test_ordinary_nll": b4a["ordinary_nll"],
        "b4a/gtdb_test_genome_macro_nll": b4a["genome_macro_nll"],
        "b4b/gen_valid_acgt": b4b["generated"]["valid_acgt_fraction"],
        "b4b/gen_gc_corr": b4b["generated"]["gc_corr_with_prompt"],
        "b4b/gen_longest_orf_bp": b4b["generated"]["longest_orf_bp_mean"],
        "b4b/gen_frame_stop_asym": b4b["generated"]["frame_stop_asymmetry"],
        "b4b/gen_kmer3_jsd": b4b["generated"]["kmer3_jsd_bits"],
        "b4b/gen_kmer6_jsd": b4b["generated"]["kmer6_jsd_bits"],
        "b4b/gen_zlib_ratio": b4b["generated"]["zlib_compression_ratio"],
    }
    if b1 is not None:
        summary_metrics["b1/regulatory_queries"] = b1["queries"]

    run.log(summary_metrics)
    run.summary.update(summary_metrics)
    run.summary["all_assigned_benchmarks_complete"] = True

    write(
        dest / "complete.json",
        {
            "complete": True,
            "model_id": model_id,
            "layers": 12,
            "width": width,
            "parameters": actual_params,
            "parameterization": item["parameterization"],
            "schedule": item["schedule"],
            "source_study": item["source_study"],
            "training_targets": item["actual_targets"],
            "checkpoint_step": step,
            "run_regulatory": run_reg,
            "strict_reload": True,
            "validation_replay_max_difference": diff,
            "parameters_unchanged": before == after,
            "native_checkpoint_files_unchanged": True,
            "manifest_sha256": mh,
            "elapsed_seconds": time.time() - t_all,
            "summary": summary_metrics,
        },
    )
    run.finish()
    torch.distributed.destroy_process_group()
    print(f"COMPLETE {model_id} elapsed={time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
