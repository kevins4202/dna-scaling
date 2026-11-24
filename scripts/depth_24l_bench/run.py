"""Frozen single-GPU evaluator for 24-layer native Savanna models across ALL 4 benchmark suites (#1, #2, #3, #4A, #4B).

Reuses the exact datasets and scoring functions of regulatory-bench-full-v1 and bio-bench-suite-v1
for 100% apples-to-apples comparison against the 12-layer official-muP family.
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
import torch
import wandb
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import setup_model_and_optimizer

# Reuse exact reference evaluator & bio-bench-suite functions
spec_ref = importlib.util.spec_from_file_location("reference", ROOT / "scripts/gtdb_250m/run.py")
ref = importlib.util.module_from_spec(spec_ref)
spec_ref.loader.exec_module(ref)

spec_bio = importlib.util.spec_from_file_location("bio_suite", ROOT / "scripts/bio_bench_suite/run.py")
bio = importlib.util.module_from_spec(spec_bio)
spec_bio.loader.exec_module(bio)

STUDY = "depth-24l-bench-v1"
REG_DATA = ROOT / "data/regulatory-bench-full-v1"
BIO_DATA = ROOT / "data/bio-bench-suite-v1"
OUT = ROOT / "reports" / STUDY
sha = ref.sha
read = ref.read
write = ref.write


def run_regulatory_scoring(engine, dest: Path, mh: str, model_id: str, run) -> dict:
    """Exact batch-1 regulatory benchmark scoring matching regulatory-bench-full-v1."""
    reg_summary = dest / "regulatory-complete.json"
    if reg_summary.exists():
        saved = read(reg_summary)
        if saved.get("manifest_sha256") == mh:
            return saved

    data_manifest = read(REG_DATA / "manifest.json")
    assert sha(REG_DATA / "records.jsonl") == data_manifest["records_sha256"]
    rows = ref.rows(REG_DATA / "records.jsonl")
    queries = {
        hashlib.sha256(s.encode()).hexdigest(): s
        for r in rows
        for s in [r["sequence"], r["promoter"], r.get("rbs")]
        if s
    }

    def score(items):
        b = len(items)
        x = torch.ones((b, 4096), device="cuda", dtype=torch.long)
        lengths = []
        for j, (_, s) in enumerate(items):
            chars = list(s.encode("ascii"))
            assert 1 < len(chars) <= 4096
            x[j, : len(chars)] = torch.tensor(chars, device="cuda")
            lengths.append(len(s) - 1)
        with torch.no_grad(), ref.frozen.reference_fft():
            o = engine((x, torch.arange(4096, device="cuda")[None, :], None))
            z = o if isinstance(o, torch.Tensor) else o[0]
            assert torch.isfinite(z[:, : max(lengths)]).all()
            ans = []
            for j, ((q, s), n) in enumerate(zip(items, lengths)):
                target = torch.tensor(list(s[1:].encode("ascii")), device="cuda")
                lp = -torch.nn.functional.cross_entropy(z[j, :n].float(), target, reduction="none")
                ans.append(
                    {
                        "query_id": q,
                        "length": n,
                        "log_likelihood": float(lp.double().sum()),
                        "mean_log_likelihood": float(lp.double().mean()),
                    }
                )
        return ans

    ordered = sorted(queries.items())
    a = score(ordered[:1])
    b = score(ordered[:1])
    replaydiff = max(abs(x["mean_log_likelihood"] - y["mean_log_likelihood"]) for x, y in zip(a, b))
    assert replaydiff <= 1e-6

    predictions = dest / "query-scores.jsonl"
    done = {}
    if predictions.exists():
        for r in ref.rows(predictions):
            assert r["manifest_sha256"] == mh and r["query_id"] not in done
            done[r["query_id"]] = r

    start = time.time()
    with predictions.open("a") as f:
        for k in range(len(ordered)):
            items = ordered[k : k + 1]
            q0 = items[0][0]
            if q0 in done:
                continue
            vals = score(items)
            for v in vals:
                v["manifest_sha256"] = mh
                f.write(json.dumps(v, allow_nan=False) + "\n")
                done[v["query_id"]] = v
            f.flush()
            if (k + 1) % 1024 == 0:
                elapsed = max(time.time() - start, 1e-6)
                run.log({"reg/queries_scored": len(done), "reg/qps": (k + 1) / elapsed})
                print(f"REG_SCORED {model_id} {len(done)}/{len(ordered)} elapsed={elapsed:.1f}s", flush=True)

    assert set(done) == set(queries)
    res = {
        "benchmark": "b1_regulatory",
        "manifest_sha256": mh,
        "queries": len(done),
        "exact_replay_max_mean_logp_difference": replaydiff,
        "query_scores_sha256": sha(predictions),
        "elapsed_seconds": time.time() - start,
    }
    write(reg_summary, res)
    return res


def main() -> None:
    manifest = read(OUT / "models.json")
    mh = sha(OUT / "models.json")
    bio_manifest = read(BIO_DATA / "manifest.json")
    for fname, expected_h in bio_manifest["files_sha256"].items():
        assert sha(BIO_DATA / fname) == expected_h, fname
    assert sha(ROOT / "data/gtdb-100m-v1/validation.jsonl") == bio_manifest["source_validation_sha256"]
    assert sha(ROOT / "data/gtdb-100m-v1/test.jsonl") == bio_manifest["source_test_sha256"]

    model_id = os.environ["DEPTH24L_MODEL_ID"]
    item = manifest["models"][model_id]
    width = int(item["width"])
    layers = int(item["layers"])
    step = int(item["step"])
    dest = OUT / model_id
    dest.mkdir(parents=True, exist_ok=True)
    assert not (dest / "complete.json").exists(), f"{model_id} already complete"

    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    assert c.hidden_size == width and c.seq_length == 4096 and c.num_layers == layers == 24
    assert not getattr(c, "use_mup", False), "24L models are native standard parameterization"
    c.load = None
    c.save = None
    initialize_megatron(global_config=c)
    torch.set_num_threads(4)

    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        engine, optimizer, _ = setup_model_and_optimizer(global_config=c, use_cache=False, iteration=0)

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
    assert diff <= 1e-6, ("Native 24L checkpoint replay failed", model_id, diff)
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
            "parameter_digest": before,
            "model_state_hashes": model_state_hashes,
        },
    )

    runid = hashlib.sha256((STUDY + "/" + model_id + "/" + mh).encode()).hexdigest()[:16]
    run = wandb.init(
        entity="ksong_",
        project="dna-scaling",
        id=runid,
        name=f"depth24l-all-{model_id}",
        group=STUDY,
        job_type="frozen-depth-benchmark",
        resume="allow",
        config={
            "manifest_sha256": mh,
            "model_id": model_id,
            "layers": layers,
            "width": width,
            "parameters": actual_params,
            "parameterization": item["parameterization"],
            "schedule": item["schedule"],
            "peak_lr": item["peak_lr"],
            "training_targets": item["actual_targets"],
            "checkpoint_step": step,
            "no_finetuning": True,
        },
        settings=wandb.Settings(disable_code=True, disable_git=True, console="off"),
    )
    write(dest / "wandb.json", {"url": run.url, "id": run.id, "manifest_sha256": mh})

    t_all = time.time()
    # Run fast biological suite first (#2, #3, #4A, #4B) so coding/test/gen results appear within ~15 min,
    # then run #1 regulatory (~25-35 min)
    print(f"START {model_id} b2_coding_mutations", flush=True)
    b2 = bio.run_coding_mutations(engine, dest, mh)
    print(f"START {model_id} b3_codon_periodicity", flush=True)
    b3 = bio.run_periodicity(engine, dest, mh)
    print(f"START {model_id} b4a_gtdb_test_nll", flush=True)
    b4a = bio.run_gtdb_test_nll(engine, dest, mh)
    print(f"START {model_id} b4b_generation_structure", flush=True)
    b4b = bio.run_generation_structure(engine, dest, mh)
    print(f"START {model_id} b1_regulatory", flush=True)
    b1 = run_regulatory_scoring(engine, dest, mh, model_id, run)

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
        "b1/regulatory_queries": b1["queries"],
    }
    run.log(summary_metrics)
    run.summary.update(summary_metrics)
    run.summary["all_4_benchmarks_complete"] = True

    write(
        dest / "complete.json",
        {
            "complete": True,
            "model_id": model_id,
            "layers": layers,
            "width": width,
            "parameters": actual_params,
            "parameterization": item["parameterization"],
            "schedule": item["schedule"],
            "peak_lr": item["peak_lr"],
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
