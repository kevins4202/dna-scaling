"""Frozen native official-muP checkpoint scoring for regulatory-bench-full-v1.

Preserves the exact batch-1 scoring function, strict reload, 8-window validation replay (<1e-6),
and parameter/file integrity checks of regulatory-bench-v1 and regulatory-bench-500m-v1.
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
import numpy as np
import torch
import wandb
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron

spec = importlib.util.spec_from_file_location("reference", ROOT / "scripts/gtdb_250m/run.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

STUDY = "regulatory-bench-full-v1"
DATA = ROOT / "data" / STUDY
OUT = ROOT / "reports" / STUDY
sha = ref.sha
read = ref.read
write = ref.write


def main() -> None:
    manifest = read(OUT / "models.json")
    mh = sha(OUT / "models.json")
    data_manifest = read(DATA / "manifest.json")
    assert sha(DATA / "records.jsonl") == data_manifest["records_sha256"]

    model_id = os.environ["REGULATORY_MODEL_ID"]
    item = manifest["models"][model_id]
    width = int(item["width"])
    step = int(item["step"])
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
    panel = ref.rows(ROOT / "data/gtdb-100m-v1/validation.jsonl")[:8]
    replay = ref.frozen.evaluate(engine, panel)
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
            "parameter_digest": before,
            "model_state_hashes": model_state_hashes,
        },
    )

    rows = ref.rows(DATA / "records.jsonl")
    queries = {
        hashlib.sha256(s.encode()).hexdigest(): s
        for r in rows
        for s in [r["sequence"], r["promoter"], r.get("rbs")]
        if s
    }

    runid = hashlib.sha256((STUDY + "/" + model_id + "/" + mh).encode()).hexdigest()[:16]
    run = wandb.init(
        entity="ksong_",
        project="dna-scaling",
        id=runid,
        name=f"regulatory-zero-shot-{model_id}",
        group=STUDY,
        job_type="frozen-benchmark",
        resume="allow",
        config={
            "manifest_sha256": mh,
            "model_id": model_id,
            "width": width,
            "parameters": item["parameters"],
            "schedule": item["schedule"],
            "training_targets": item["actual_targets"],
            "checkpoint_step": step,
            "base_peak_lr": 0.003,
            "no_finetuning": True,
            "batch_size": 1,
            "eos_token_id": None,
        },
        settings=wandb.Settings(disable_code=True, disable_git=True, console="off"),
    )
    write(dest / "wandb.json", {"url": run.url, "id": run.id, "manifest_sha256": mh})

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
    write(
        dest / "scoring-diagnostics.json",
        {
            "exact_replay_max_mean_logp_difference": replaydiff,
            "eos_token_id": None,
            "fixed_context": 4096,
            "manifest_sha256": mh,
        },
    )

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
            if k % 512 == 0:
                elapsed = max(time.time() - start, 1e-6)
                run.log(
                    {
                        "queries_scored": len(done),
                        "elapsed_seconds": elapsed,
                        "throughput_queries_per_second": (k + 1) / elapsed,
                    }
                )
                print("SCORED", model_id, len(done), len(ordered), flush=True)

    assert set(done) == set(queries)
    after = ref.helpers.parameter_digest(engine.module)
    assert before == after
    for f, h in model_state_hashes.items():
        assert sha(ROOT / f) == h, f

    write(
        dest / "complete.json",
        {
            "complete": True,
            "model_id": model_id,
            "width": width,
            "parameters": item["parameters"],
            "schedule": item["schedule"],
            "training_targets": item["actual_targets"],
            "checkpoint_step": step,
            "queries": len(done),
            "strict_reload": True,
            "validation_replay_max_difference": diff,
            "parameters_unchanged": before == after,
            "native_checkpoint_files_unchanged": True,
            "query_scores_sha256": sha(predictions),
            "manifest_sha256": mh,
            "elapsed_seconds": time.time() - start,
            "eos_token_id": None,
        },
    )
    run.summary["scoring_complete"] = True
    run.summary["queries"] = len(done)
    run.finish()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
