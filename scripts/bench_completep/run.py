"""Frozen single-GPU evaluator for any bench-completep-* study (ALL 5 white-box suites on CompleteP checkpoints)."""
import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/gtdb_completep"))

spec_acp = importlib.util.spec_from_file_location("adapter_completep", ROOT / "scripts/gtdb_completep/adapter.py")
adapter_cp = importlib.util.module_from_spec(spec_acp)
spec_acp.loader.exec_module(adapter_cp)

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

spec_rdd = importlib.util.spec_from_file_location("realism_diag", ROOT / "scripts/realism_distance_diag/run.py")
rdd = importlib.util.module_from_spec(spec_rdd)
spec_rdd.loader.exec_module(rdd)

STUDY = os.environ["BENCH_COMPLETEP_STUDY"]
BIO_DATA = ROOT / "data/bio-bench-suite-v1"
REG_DATA = ROOT / "data/regulatory-bench-full-v1"
RDD_DATA = ROOT / "data/realism-distance-diag-v1"
OUT = ROOT / "reports" / STUDY
sha = ref.sha
read = ref.read
write = ref.write


def run_distance_diagnosis(engine, dest: Path, mh: str, model_id: str, item: dict, actual_params: int) -> dict:
    """Exact same 3,072-bp Distance-from-Prompt + 5-condition Diagnosis as realism-distance-diag-v1."""
    out_path = dest / "distance-diagnosis.json"
    if out_path.exists():
        saved = read(out_path)
        if saved.get("manifest_sha256") == mh:
            return saved

    t0 = time.time()
    prompts = ref.rows(RDD_DATA / "prompts.jsonl")
    cal_rows = ref.rows(RDD_DATA / "natural-calibration.jsonl")
    cal_info = rdd.compute_calibration_and_control(cal_rows)
    cal_stats = cal_info["calibration_feature_stats"]

    gen_3072 = rdd.load_or_generate(engine, dest, "dist_3072.jsonl", prompts, [p["prompt_512"] for p in prompts], 3072, 1000, mh)
    diag_nat2048 = rdd.load_or_generate(engine, dest, "diag_nat2048.jsonl", prompts, [p["nat_prefix_2048"] for p in prompts], 512, 2000, mh)
    diag_nat512 = rdd.load_or_generate(engine, dest, "diag_nat512.jsonl", prompts, [p["nat_prefix_2048"][-512:] for p in prompts], 512, 3000, mh)
    diag_nat128 = rdd.load_or_generate(engine, dest, "diag_nat128.jsonl", prompts, [p["nat_prefix_2048"][-128:] for p in prompts], 512, 4000, mh)
    diag_nat32 = rdd.load_or_generate(engine, dest, "diag_nat32.jsonl", prompts, [p["nat_prefix_2048"][-32:] for p in prompts], 512, 5000, mh)

    prompt_gcs = [p["prompt_gc"] for p in prompts]
    nat_3072 = [p["natural_3072"] for p in prompts]
    distance_bins = {}
    for b in range(6):
        lo, hi = b * 512, (b + 1) * 512
        gw = [g[lo:hi] for g in gen_3072]
        nw = [n[lo:hi] for n in nat_3072]
        distance_bins[f"W{b + 1}_{lo}_{hi}"] = rdd.summarize_window_set(gw, prompt_gcs, nw, cal_stats)

    nat_w5 = [p["nat_target_512"] for p in prompts]
    gen_prefix_2048_w5 = [g[1536:2048] for g in gen_3072]
    diagnosis = {
        "gen_prefix_2048": rdd.summarize_window_set(gen_prefix_2048_w5, prompt_gcs, nat_w5, cal_stats),
        "nat_prefix_2048": rdd.summarize_window_set(diag_nat2048, prompt_gcs, nat_w5, cal_stats),
        "nat_prefix_512": rdd.summarize_window_set(diag_nat512, prompt_gcs, nat_w5, cal_stats),
        "nat_prefix_128": rdd.summarize_window_set(diag_nat128, prompt_gcs, nat_w5, cal_stats),
        "nat_prefix_32": rdd.summarize_window_set(diag_nat32, prompt_gcs, nat_w5, cal_stats),
    }
    res = {
        "benchmark": "b5_realism_distance_diagnosis",
        "model_id": model_id,
        "layers": int(item["layers"]),
        "width": int(item["width"]),
        "parameters": actual_params,
        "calibration_and_control": cal_info,
        "distance_bins": distance_bins,
        "diagnosis": diagnosis,
        "manifest_sha256": mh,
        "elapsed_seconds": time.time() - t0,
    }
    write(out_path, res)
    return res


def main() -> None:
    manifest = read(OUT / "models.json")
    mh = sha(OUT / "models.json")

    # Verify all 3 frozen benchmark dataset manifests
    bio_manifest = read(BIO_DATA / "manifest.json")
    for fname, expected_h in bio_manifest["files_sha256"].items():
        assert sha(BIO_DATA / fname) == expected_h, fname
    assert sha(ROOT / "data/gtdb-100m-v1/validation.jsonl") == bio_manifest["source_validation_sha256"]
    assert sha(ROOT / "data/gtdb-100m-v1/test.jsonl") == bio_manifest["source_test_sha256"]
    reg_manifest = read(REG_DATA / "manifest.json")
    assert sha(REG_DATA / "records.jsonl") == reg_manifest["records_sha256"]
    rdd_manifest = read(RDD_DATA / "manifest.json")
    for fname, expected_h in rdd_manifest["files_sha256"].items():
        assert sha(RDD_DATA / fname) == expected_h, fname

    model_id = os.environ["BENCH_COMPLETEP_MODEL_ID"]
    item = manifest["models"][model_id]
    layers = int(item["layers"])
    width = int(item["width"])
    step = int(item["step"])
    lw = f"L{layers}-w{width}"
    dest = OUT / model_id
    dest.mkdir(parents=True, exist_ok=True)
    assert not (dest / "complete.json").exists(), f"{model_id} already complete"

    src_proto = read(ROOT / item["source_protocol"])
    expected_params = int(src_proto["parameter_counts"][lw])

    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    assert c.hidden_size == width and c.seq_length == 4096 and c.num_layers == layers and c.use_mup
    c.load = None
    c.save = None
    initialize_megatron(global_config=c)
    torch.set_num_threads(4)

    family = read(ROOT / item["family_shapes"])
    setup = adapter_cp.install(family)
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        engine, optimizer, _ = setup(global_config=c, use_cache=False, iteration=0)

    def forbid(*a, **kw):
        raise RuntimeError("Frozen benchmark forbids optimizer updates")

    engine.step = forbid
    engine.optimizer.step = forbid

    actual_params = sum(p.numel() for p in engine.module.parameters())
    assert actual_params == expected_params, (actual_params, expected_params)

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
    assert diff <= 1e-6, ("Native CompleteP checkpoint replay failed", model_id, diff)
    write(
        dest / "reload.json",
        {
            "model_id": model_id,
            "layers": layers,
            "width": width,
            "strict_module_reload": True,
            "optimizer_updates_forbidden": True,
            "validation_replay_windows": 8,
            "max_window_nll_difference": diff,
            "limit": 1e-6,
            "manifest_sha256": mh,
            "parameter_digest": before,
            "model_state_hashes": model_state_hashes,
        },
    )

    runid = hashlib.sha256((STUDY + "/" + model_id + "/" + mh).encode()).hexdigest()[:16]
    run = wandb.init(
        entity="ksong_",
        project="dna-scaling",
        id=runid,
        name=f"benchcp-{model_id}",
        group=STUDY,
        job_type="frozen-completep-benchmark",
        resume="allow",
        config={
            "manifest_sha256": mh,
            "model_id": model_id,
            "layers": layers,
            "width": width,
            "parameters": actual_params,
            "parameterization": "completep_alpha1_bucket1",
            "schedule": "cosine",
            "base_peak_lr": item["base_peak_lr"],
            "training_targets": item["actual_targets"],
            "checkpoint_step": step,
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
    b4b = None
    if item.get("run_generation_structure", True):
        print(f"START {model_id} b4b_generation_structure", flush=True)
        b4b = bio.run_generation_structure(engine, dest, mh)
    print(f"START {model_id} b1_regulatory", flush=True)
    b1 = d24.run_regulatory_scoring(engine, dest, mh, model_id, run)

    b5 = None
    if item.get("run_distance_diagnosis", True):
        print(f"START {model_id} b5_distance_diagnosis", flush=True)
        b5 = run_distance_diagnosis(engine, dest, mh, model_id, item, actual_params)

    after = ref.helpers.parameter_digest(engine.module)
    assert before == after
    for f, h in model_state_hashes.items():
        assert sha(ROOT / f) == h, f

    summary_metrics = {
        "b2/auroc_syn3_vs_mis3": b2["aurocs"]["syn_pos3_vs_mis_pos3_total_lp"],
        "b2/auroc_syn3_vs_mis12": b2["aurocs"]["syn_pos3_vs_mis_pos12_total_lp"],
        "b2/auroc_syn3_vs_nonsense": b2["aurocs"]["syn_pos3_vs_nonsense_total_lp"],
        "b2/auroc_inframe3_vs_fs1_post_orf": b2["aurocs"]["inframe_3bp_vs_frameshift_1bp_post_orf_mean_lp"],
        "b2/pos1_nll": b2["annotated_orf_codon_nll"]["pos1_nll"],
        "b2/pos2_nll": b2["annotated_orf_codon_nll"]["pos2_nll"],
        "b2/pos3_wobble_nll": b2["annotated_orf_codon_nll"]["pos3_wobble_nll"],
        "b3/wobble_excess_nll": b2["annotated_orf_codon_nll"]["wobble_excess_pos3_minus_mean12"],
        "b3/p3_excess_autocorr": b3["period3_excess_autocorr_mean"],
        "b3/p3_fft_snr_mean": b3["period3_fft_snr_mean"],
        "b4a/gtdb_test_ordinary_nll": b4a["ordinary_nll"],
        "b4a/gtdb_test_genome_macro_nll": b4a["genome_macro_nll"],
    }
    if b4b is not None:
        summary_metrics.update(
            {
                "b4b/gen_valid_acgt": b4b["generated"]["valid_acgt_fraction"],
                "b4b/gen_gc_corr": b4b["generated"]["gc_corr_with_prompt"],
                "b4b/gen_longest_orf_bp": b4b["generated"]["longest_orf_bp_mean"],
                "b4b/gen_frame_stop_asym": b4b["generated"]["frame_stop_asymmetry"],
                "b4b/gen_kmer3_jsd": b4b["generated"]["kmer3_jsd_bits"],
                "b4b/gen_kmer6_jsd": b4b["generated"]["kmer6_jsd_bits"],
                "b4b/gen_zlib_ratio": b4b["generated"]["zlib_compression_ratio"],
            }
        )
    summary_metrics["b1/regulatory_queries"] = b1["queries"]
    if b5 is not None:
        summary_metrics.update(
            {
                "b5/w1_structure_gap": b5["distance_bins"]["W1_0_512"]["structure_gap_score"],
                "b5/w6_structure_gap": b5["distance_bins"]["W6_2560_3072"]["structure_gap_score"],
                "b5/w1_gc_abs_err": b5["distance_bins"]["W1_0_512"]["means"]["gc_abs_err"],
                "b5/w6_gc_abs_err": b5["distance_bins"]["W6_2560_3072"]["means"]["gc_abs_err"],
                "b5/diag_gen2048_gap": b5["diagnosis"]["gen_prefix_2048"]["structure_gap_score"],
                "b5/diag_nat2048_gap": b5["diagnosis"]["nat_prefix_2048"]["structure_gap_score"],
                "b5/diag_nat32_gap": b5["diagnosis"]["nat_prefix_32"]["structure_gap_score"],
                "b5/diag_gen2048_kmer3_jsd": b5["diagnosis"]["gen_prefix_2048"]["kmer3_jsd_bits"],
                "b5/diag_nat2048_kmer3_jsd": b5["diagnosis"]["nat_prefix_2048"]["kmer3_jsd_bits"],
            }
        )
    run.log(summary_metrics)
    run.summary.update(summary_metrics)
    run.summary["all_benchmarks_complete"] = True

    write(
        dest / "complete.json",
        {
            "complete": True,
            "model_id": model_id,
            "layers": layers,
            "width": width,
            "parameters": actual_params,
            "parameterization": "completep_alpha1_bucket1",
            "schedule": "cosine",
            "base_peak_lr": item["base_peak_lr"],
            "training_targets": item["actual_targets"],
            "checkpoint_step": step,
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
