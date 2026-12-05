"""Stage 1: Inference-time alignment ablation on frozen CompleteP checkpoint (zero retraining).

Modes (via POSTTRAIN_STAGE1_MODE):
  - temp09    : T = 0.90 sampling on all 64 held-out prompts (0 -> 3,072 bp)
  - topp095   : top_p = 0.95 (T = 1.0) nucleus sampling on all 64 held-out prompts (0 -> 3,072 bp)
  - bon_seq   : Sequence-level Best-of-N (N = 1, 2, 4, 8) on 32 GC-stratified held-out prompts (0 -> 3,072 bp),
                scored simultaneously under BOTH R_gc_only (Goodhart control) and R_full (verifiable bio reward).
  - bon_chunk : Chunk-level Best-of-4 (greedy per-512-bp chunk selection) on 32 GC-stratified held-out prompts
                under R_full (or R_gc_only via POSTTRAIN_REWARD_MODE).

Reports ALL 9 individual structural features (GC drift, 3-mer JSD, ORF frac, frame-stop asym,
homo6, max_homo, repeat_k8_density, repeat_k8_spacing, 4-mer entropy, zlib_ratio) + Structure Gap.
"""
from __future__ import annotations
import contextlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/gtdb_completep"))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import torch.nn.functional as F
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron

import rewards

spec_acp = importlib.util.spec_from_file_location("adapter_completep", ROOT / "scripts/gtdb_completep/adapter.py")
adapter_cp = importlib.util.module_from_spec(spec_acp)
spec_acp.loader.exec_module(adapter_cp)

spec_ref = importlib.util.spec_from_file_location("reference", ROOT / "scripts/gtdb_250m/run.py")
ref = importlib.util.module_from_spec(spec_ref)
spec_ref.loader.exec_module(ref)

spec_rdd = importlib.util.spec_from_file_location("realism_diag", ROOT / "scripts/realism_distance_diag/run.py")
rdd = importlib.util.module_from_spec(spec_rdd)
spec_rdd.loader.exec_module(rdd)

RDD_DATA = ROOT / "data/realism-distance-diag-v1"
PT_DATA = ROOT / "data/posttrain-completep-v1"
STUDY = os.environ.get("POSTTRAIN_STUDY", "posttrain-completep-12l-w1024-v1")
OUT = ROOT / "reports" / STUDY / "stage1_decoding"


def sample_next_tokens(
    logits: torch.Tensor,
    generators: list[torch.Generator],
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    scaled = logits.float() / max(temperature, 1e-5)
    probs = F.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sorted_probs, dim=-1)
        remove = cum - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)
    out = torch.empty(logits.shape[0], device=logits.device, dtype=torch.long)
    for j in range(logits.shape[0]):
        out[j] = torch.multinomial(probs[j], num_samples=1, generator=generators[j])[0]
    return out


def register_contiguous_hooks(module):
    hooks = []
    for mod in module.modules():
        if mod.__class__.__name__ in ("RowParallelLinear", "ColumnParallelLinear"):
            hooks.append(
                mod.register_forward_pre_hook(
                    lambda _m, inp: (inp[0].contiguous(),) + inp[1:]
                    if (inp and isinstance(inp[0], torch.Tensor) and not inp[0].is_contiguous())
                    else inp
                )
            )
    return hooks


def generate_continuations(
    engine,
    prefixes: list[str],
    gen_len: int,
    seed_offset: int,
    tag: str,
    temperature: float = 1.0,
    top_p: float = 1.0,
    init_batch_size: int = 64,
) -> list[str]:
    t0 = time.time()
    hooks = register_contiguous_hooks(engine.module)
    batch_size = min(init_batch_size, max(1, len(prefixes)))
    outputs = []
    try:
        start_idx = 0
        while start_idx < len(prefixes):
            cur_bs = min(batch_size, len(prefixes) - start_idx)
            batch_pref = prefixes[start_idx : start_idx + cur_bs]
            plen = len(batch_pref[0])
            assert all(len(p) == plen for p in batch_pref) and plen + gen_len <= 4096
            try:
                buf = torch.ones((cur_bs, 4096), device="cuda", dtype=torch.long)
                for j, pseq in enumerate(batch_pref):
                    buf[j, :plen] = torch.tensor(list(pseq.encode("ascii")), device="cuda")
                pos_ids = torch.arange(4096, device="cuda")[None, :].expand(cur_bs, 4096).contiguous()
                gens = [
                    torch.Generator(device="cuda").manual_seed(6200 + seed_offset + start_idx + j)
                    for j in range(cur_bs)
                ]
                with torch.no_grad():
                    for step in range(gen_len):
                        cur_pos = plen + step
                        out = engine((buf, pos_ids, None))
                        z = out if isinstance(out, torch.Tensor) else out[0]
                        buf[:, cur_pos] = sample_next_tokens(
                            z[:, cur_pos - 1, :], gens, temperature=temperature, top_p=top_p
                        )
                        if (step + 1) % 512 == 0 or (step + 1) == gen_len:
                            print(
                                f"GEN {tag} bs={cur_bs} idx={start_idx}..{start_idx + cur_bs - 1} step={step + 1}/{gen_len} elapsed={time.time() - t0:.1f}s",
                                flush=True,
                            )
                for j in range(cur_bs):
                    toks = buf[j, plen : plen + gen_len].cpu().tolist()
                    outputs.append("".join(chr(t) if 32 <= t < 127 else "N" for t in toks))
                start_idx += cur_bs
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and batch_size > 4:
                    torch.cuda.empty_cache()
                    batch_size //= 2
                    print(f"OOM {tag}, retrying bs={batch_size}", flush=True)
                else:
                    raise
    finally:
        for h in hooks:
            h.remove()
    return outputs


def evaluate_3072_set(prompts: list[dict], gens: list[str], cal_stats: dict) -> dict:
    prompt_gcs = [p["prompt_gc"] for p in prompts]
    nat_3072 = [p["natural_3072"] for p in prompts]
    distance_bins = {}
    for b in range(6):
        lo, hi = b * 512, (b + 1) * 512
        gw = [g[lo:hi] for g in gens]
        nw = [n[lo:hi] for n in nat_3072]
        distance_bins[f"W{b + 1}_{lo}_{hi}"] = rdd.summarize_window_set(gw, prompt_gcs, nw, cal_stats)
    # W4 ([1536:2048]) corresponds to generated positions [2048:2560] from prompt start (Gen 2048 target!)
    nat_w5 = [p["nat_target_512"] for p in prompts]
    gen_w5 = [g[1536:2048] for g in gens]
    gen_prefix_2048 = rdd.summarize_window_set(gen_w5, prompt_gcs, nat_w5, cal_stats)
    return {"n_prompts": len(prompts), "distance_bins": distance_bins, "gen_prefix_2048": gen_prefix_2048}


def load_base_engine(c: GlobalConfig):
    family_path = Path(os.environ.get("POSTTRAIN_FAMILY_SHAPES", str(ROOT / "reports/gtdb-completep-12l-2b-v1/family-shapes-L12.json")))
    ckpt_dir = Path(os.environ.get("POSTTRAIN_CKPT_DIR", str(ROOT / "checkpoints/gtdb-completep-12l-2b-v1/L12-w1024/L12-w1024-d2000m")))
    step = int(os.environ.get("POSTTRAIN_CKPT_STEP", "61035"))
    val_endpoint = Path(os.environ.get("POSTTRAIN_VAL_ENDPOINT", str(ROOT / "reports/gtdb-completep-12l-2b-v1/L12-w1024/L12-w1024-d2000m/eval-step61035-validation.json")))

    family = json.loads(family_path.read_text())
    setup = adapter_cp.install(family)
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        engine, _, _ = setup(global_config=c, use_cache=False, iteration=0)
        ckpt, client = engine.load_checkpoint(
            str(ckpt_dir),
            tag=f"global_step{step}",
            load_optimizer_states=False,
            load_lr_scheduler_states=False,
            load_module_strict=True,
        )
    assert ckpt and client["iteration"] == step
    engine.eval()

    expected = ref.read(val_endpoint)["evaluation"]["records"][:8]
    panel8 = ref.rows(ROOT / "data/gtdb-100m-v1/validation.jsonl")[:8]
    replay = ref.frozen.evaluate(engine, panel8)
    engine.eval()
    diff = max(abs(a["nll_sum"] / a["tokens"] - b["nll_sum"] / b["tokens"]) for a, b in zip(expected, replay["records"]))
    assert diff <= 1e-6, f"Base checkpoint reload diff too high: {diff}"
    print(f"LOADED_BASE_ENGINE diff={diff:.2e}", flush=True)
    return engine


def select_gc_stratified_subset(prompts: list[dict], per_quartile: int = 8) -> list[dict]:
    by_q = {q: [p for p in prompts if int(p["gc_quartile"]) == q] for q in range(4)}
    out = []
    for q in range(4):
        out.extend(by_q[q][:per_quartile])
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("POSTTRAIN_STAGE1_MODE", "topp095")
    assert mode in ("temp09", "topp095", "bon_seq", "bon_chunk"), mode

    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    c.load = None
    c.save = None
    initialize_megatron(global_config=c)
    torch.set_num_threads(4)

    engine = load_base_engine(c)
    prompts_all = ref.rows(RDD_DATA / "prompts.jsonl")
    cal_rows = ref.rows(RDD_DATA / "natural-calibration.jsonl")
    cal_stats = rdd.compute_calibration_and_control(cal_rows)["calibration_feature_stats"]

    thresholds = rewards.DEFAULT_TRAIN_THRESHOLDS
    if (PT_DATA / "manifest.json").exists():
        thresholds = json.loads((PT_DATA / "manifest.json").read_text())["thresholds"]

    t0 = time.time()
    if mode in ("temp09", "topp095"):
        temp = 0.90 if mode == "temp09" else 1.0
        top_p = 1.0 if mode == "temp09" else 0.95
        gens = generate_continuations(
            engine,
            [p["prompt_512"] for p in prompts_all],
            gen_len=3072,
            seed_offset=1000,
            tag=mode,
            temperature=temp,
            top_p=top_p,
        )
        (OUT / f"{mode}_3072.jsonl").write_text(
            "\n".join(json.dumps({"prompt_idx": p["prompt_idx"], "generated": g}) for p, g in zip(prompts_all, gens)) + "\n"
        )
        res = evaluate_3072_set(prompts_all, gens, cal_stats)
        res.update({"mode": mode, "temperature": temp, "top_p": top_p, "elapsed_seconds": time.time() - t0})
        ref.write(OUT / f"{mode}_summary.json", res)
        print(f"DONE {mode} gen2048_jsd={res['gen_prefix_2048']['kmer3_jsd_bits']*1e3:.2f} w6_gc={res['distance_bins']['W6_2560_3072']['means']['gc_abs_err']:.4f}", flush=True)

    elif mode == "bon_seq":
        # Generate N=8 independent 3,072-bp rollouts ONCE on 32 GC-stratified held-out prompts (256 rollouts total)
        sub = select_gc_stratified_subset(prompts_all, per_quartile=8)
        n_max = 8
        bank_path = OUT / "bon_seq_bank_n8.jsonl"
        if bank_path.exists():
            recs = ref.rows(bank_path)
            assert len(recs) == len(sub) * n_max
            all_gens = [r["generated"] for r in recs]
        else:
            prefixes = [p["prompt_512"] for p in sub for _ in range(n_max)]
            all_gens = generate_continuations(
                engine, prefixes, gen_len=3072, seed_offset=20000, tag="bon_seq_n8", temperature=1.0, top_p=1.0
            )
            recs = [
                {"prompt_idx": sub[i // n_max]["prompt_idx"], "rollout_idx": i % n_max, "generated": g}
                for i, g in enumerate(all_gens)
            ]
            bank_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")

        # Score exact N = 1, 2, 4, 8 under BOTH R_gc_only (Goodhart control) and R_full
        curves = {"full": {}, "gc_only": {}}
        for rmode in ("full", "gc_only"):
            for n_cand in (1, 2, 4, 8):
                chosen = []
                chosen_rewards = []
                for pi, p in enumerate(sub):
                    cands = all_gens[pi * n_max : pi * n_max + n_cand]
                    scored = [(rewards.score_rollout(p["prompt_512"], g, thresholds, mode=rmode)["reward"], g) for g in cands]
                    best_r, best_g = max(scored, key=lambda kv: kv[0])
                    chosen.append(best_g)
                    chosen_rewards.append(best_r)
                ev = evaluate_3072_set(sub, chosen, cal_stats)
                ev["mean_chosen_reward"] = float(np.mean(chosen_rewards))
                curves[rmode][f"N={n_cand}"] = ev
                print(
                    f"BON_SEQ reward={rmode:7s} N={n_cand} gen2048_jsd={ev['gen_prefix_2048']['kmer3_jsd_bits']*1e3:.2f} "
                    f"w6_gc={ev['distance_bins']['W6_2560_3072']['means']['gc_abs_err']:.4f} "
                    f"w6_rep={ev['distance_bins']['W6_2560_3072']['means']['repeat_k8_density']:.4f} "
                    f"w6_orf={ev['distance_bins']['W6_2560_3072']['means']['longest_orf_frac']:.4f}",
                    flush=True,
                )
        ref.write(OUT / "bon_seq_summary.json", {"mode": "bon_seq", "n_prompts": len(sub), "thresholds": thresholds, "curves": curves, "elapsed_seconds": time.time() - t0})

    elif mode == "bon_chunk":
        # Chunk-level greedy Best-of-4 across 6 x 512-bp chunks on 32 GC-stratified held-out prompts
        rmode = os.environ.get("POSTTRAIN_REWARD_MODE", "full")
        n_cand = int(os.environ.get("POSTTRAIN_CHUNK_N", "4"))
        sub = select_gc_stratified_subset(prompts_all, per_quartile=8)
        cur_prefixes = [p["prompt_512"] for p in sub]
        acc_gens = ["" for _ in sub]
        for chunk_idx in range(6):
            exp_prefixes = [pref for pref in cur_prefixes for _ in range(n_cand)]
            cand_chunks = generate_continuations(
                engine,
                exp_prefixes,
                gen_len=512,
                seed_offset=40000 + chunk_idx * 1000,
                tag=f"bon_chunk_{rmode}_c{chunk_idx}",
                temperature=1.0,
                top_p=1.0,
            )
            for pi, p in enumerate(sub):
                cands = cand_chunks[pi * n_cand : (pi + 1) * n_cand]
                best_c = max(cands, key=lambda ch: rewards.score_chunk(p["prompt_512"], ch, thresholds, mode=rmode)["reward"])
                acc_gens[pi] += best_c
                cur_prefixes[pi] += best_c
        (OUT / f"bon_chunk_{rmode}_n{n_cand}_3072.jsonl").write_text(
            "\n".join(json.dumps({"prompt_idx": p["prompt_idx"], "generated": g}) for p, g in zip(sub, acc_gens)) + "\n"
        )
        res = evaluate_3072_set(sub, acc_gens, cal_stats)
        res.update({"mode": f"bon_chunk_{rmode}_n{n_cand}", "reward_mode": rmode, "n_cand": n_cand, "thresholds": thresholds, "elapsed_seconds": time.time() - t0})
        ref.write(OUT / f"bon_chunk_{rmode}_n{n_cand}_summary.json", res)
        print(f"DONE bon_chunk_{rmode}_n{n_cand} gen2048_jsd={res['gen_prefix_2048']['kmer3_jsd_bits']*1e3:.2f} w6_gc={res['distance_bins']['W6_2560_3072']['means']['gc_abs_err']:.4f}", flush=True)

    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
