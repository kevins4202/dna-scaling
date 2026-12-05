"""Stage 4: Unified Held-Out Evaluation & Anti-Reward-Hacking Audit for post-trained checkpoints (DPO / GRPO).

Loads a saved post-trained Savanna checkpoint and runs ALL frozen held-out benchmarks at T=1.0:
  - 0 -> 3.0 kb Distance Drift + 5-Prefix Exposure-Bias Intervention (64 held-out genomes, all 9 individual features)
  - GTDB Test NLL (512 untouched test genomes)
  - Coding Mutations + Codon Pos 1/2/3 NLL (256 held-out genes: Syn/Stop, Syn/Mis12, 3bp/FS1, Pos 2 NLL)
  - Regulatory Expression (Kosuri + 4 controls)
"""
from __future__ import annotations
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
sys.path.insert(0, str(Path(__file__).parent))

import torch
import wandb
from scipy.stats import spearmanr
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron

spec_acp = importlib.util.spec_from_file_location("adapter_completep", ROOT / "scripts/gtdb_completep/adapter.py")
adapter_cp = importlib.util.module_from_spec(spec_acp)
spec_acp.loader.exec_module(adapter_cp)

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

STUDY = os.environ.get("POSTTRAIN_STUDY", "posttrain-completep-12l-w1024-v1")
RDD_DATA = ROOT / "data/realism-distance-diag-v1"
REG_DATA = ROOT / "data/regulatory-bench-full-v1"


def compute_kosuri_rho(dest: Path) -> float:
    kos_recs = []
    with (REG_DATA / "records.jsonl").open() as f:
        for line in f:
            if '"kosuri_protein"' in line:
                r = json.loads(line)
                r["qid"] = hashlib.sha256(r["sequence"].encode()).hexdigest()
                kos_recs.append(r)
    scores = {}
    with (dest / "query-scores.jsonl").open() as f:
        for line in f:
            q = json.loads(line)
            scores[q["query_id"]] = float(q["mean_log_likelihood"])
    xs = [scores[r["qid"]] for r in kos_recs if r["qid"] in scores]
    ys = [float(r["target"]) for r in kos_recs if r["qid"] in scores]
    return float(spearmanr(xs, ys).statistic)


def main() -> None:
    run_tag = os.environ["POSTTRAIN_EVAL_TAG"]
    ckpt_dir = Path(os.environ["POSTTRAIN_EVAL_CKPT_DIR"])
    ckpt_step = int(os.environ["POSTTRAIN_EVAL_STEP"])
    family_path = Path(os.environ.get("POSTTRAIN_FAMILY_SHAPES", str(ROOT / "reports/gtdb-completep-12l-2b-v1/family-shapes-L12.json")))
    dest = ROOT / "reports" / STUDY / "stage4_eval" / run_tag
    dest.mkdir(parents=True, exist_ok=True)

    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    c.load = None
    c.save = None
    initialize_megatron(global_config=c)
    torch.set_num_threads(4)

    family = json.loads(family_path.read_text())
    setup = adapter_cp.install(family)
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        engine, _, _ = setup(global_config=c, use_cache=False, iteration=0)
        ckpt, client = engine.load_checkpoint(
            str(ckpt_dir),
            tag=f"global_step{ckpt_step}",
            load_optimizer_states=False,
            load_lr_scheduler_states=False,
            load_module_strict=True,
        )
    assert ckpt and client["iteration"] == ckpt_step
    engine.eval()

    mh = hashlib.sha256(f"{STUDY}/{run_tag}/{ckpt_dir}/step{ckpt_step}".encode()).hexdigest()
    t0 = time.time()

    # 1. Distance Drift (0 -> 3.0 kb) + 5-Prefix Causal Intervention (all 9 individual features saved!)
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
        distance_bins[f"W{b + 1}_{lo}_{hi}"] = rdd.summarize_window_set(
            [g[lo:hi] for g in gen_3072], prompt_gcs, [n[lo:hi] for n in nat_3072], cal_stats
        )
    nat_w5 = [p["nat_target_512"] for p in prompts]
    diagnosis = {
        "gen_prefix_2048": rdd.summarize_window_set([g[1536:2048] for g in gen_3072], prompt_gcs, nat_w5, cal_stats),
        "nat_prefix_2048": rdd.summarize_window_set(diag_nat2048, prompt_gcs, nat_w5, cal_stats),
        "nat_prefix_512": rdd.summarize_window_set(diag_nat512, prompt_gcs, nat_w5, cal_stats),
        "nat_prefix_128": rdd.summarize_window_set(diag_nat128, prompt_gcs, nat_w5, cal_stats),
        "nat_prefix_32": rdd.summarize_window_set(diag_nat32, prompt_gcs, nat_w5, cal_stats),
    }
    ref.write(
        dest / "distance-diagnosis.json",
        {"run_tag": run_tag, "distance_bins": distance_bins, "diagnosis": diagnosis, "manifest_sha256": mh},
    )

    # 2. Alignment-Tax Check: GTDB Test NLL, Coding Mutations + Pos 1/2/3 NLL, Regulatory Kosuri
    b2 = bio.run_coding_mutations(engine, dest, mh)
    b4a = bio.run_gtdb_test_nll(engine, dest, mh)
    run = wandb.init(mode="disabled")
    d24.run_regulatory_scoring(engine, dest, mh, run_tag, run)
    kosuri_rho = compute_kosuri_rho(dest)

    summary = {
        "run_tag": run_tag,
        "checkpoint_dir": str(ckpt_dir),
        "checkpoint_step": ckpt_step,
        "gtdb_test_nll": b4a["ordinary_nll"],
        "syn_stop_auroc": b2["aurocs"]["syn_pos3_vs_nonsense_total_lp"],
        "syn_mis12_auroc": b2["aurocs"]["syn_pos3_vs_mis_pos12_total_lp"],
        "fs_3bp_auroc": b2["aurocs"]["inframe_3bp_vs_frameshift_1bp_post_orf_mean_lp"],
        "pos2_nll": b2["annotated_orf_codon_nll"]["pos2_nll"],
        "kosuri_rho": kosuri_rho,
        "w1_gc_err": distance_bins["W1_0_512"]["means"]["gc_abs_err"],
        "w6_gc_err": distance_bins["W6_2560_3072"]["means"]["gc_abs_err"],
        "real2048_kmer3_jsd_mbits": diagnosis["nat_prefix_2048"]["kmer3_jsd_bits"] * 1e3,
        "gen2048_kmer3_jsd_mbits": diagnosis["gen_prefix_2048"]["kmer3_jsd_bits"] * 1e3,
        "gen2048_individual_means": diagnosis["gen_prefix_2048"]["means"],
        "gen2048_structure_gap": diagnosis["gen_prefix_2048"]["structure_gap_score"],
        "elapsed_seconds": time.time() - t0,
    }
    ref.write(dest / "complete.json", summary)
    print("POSTTRAIN_EVAL_COMPLETE", json.dumps(summary, indent=2), flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
