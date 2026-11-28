"""Frozen single-GPU runner for realism-distance-diag-v1.

Runs:
1. Distance-from-Prompt Deterioration: 64 held-out prompts (512 bp) -> 3,072 bp continuations
   sliced into 6 x 512-bp windows (W1..W6) with white-box biological realism & repeat metrics +
   standardized Structure Retention Score (and composition-preserving repeat-perturbation control).
2. Controlled Deterioration Diagnosis on target window W5 ([2048:2560], 512 bp):
   - Gen-Prefix-2048 (reused from W5 of #1: 512 real + 1,536 self-generated)
   - Nat-Prefix-2048 (2,048 real bases -> 512 bp) [Exposure-Bias control]
   - Nat-Prefix-512, Nat-Prefix-128, Nat-Prefix-32 [Context-Memory controls]
"""
import collections
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/gtdb_mup_grid"))
import adapter
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import setup_model_and_optimizer

spec_ref = importlib.util.spec_from_file_location("reference", ROOT / "scripts/gtdb_250m/run.py")
ref = importlib.util.module_from_spec(spec_ref)
spec_ref.loader.exec_module(ref)

STUDY = "realism-distance-diag-v1"
DATA = ROOT / "data" / STUDY
OUT = ROOT / "reports" / STUDY
sha = ref.sha
read = ref.read
write = ref.write

ACGT_SET = set("ACGT")
STOPS = {"TAA", "TAG", "TGA"}
REV_COMP = str.maketrans("ACGT", "TGCA")
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def kmer_distribution(seqs: list[str], k: int) -> np.ndarray:
    counts = np.zeros(4 ** k, dtype=np.float64)
    mask = (1 << (2 * k)) - 1
    for s in seqs:
        code = 0
        valid = 0
        for ch in s.upper():
            b = BASE_TO_IDX.get(ch)
            if b is None:
                code = 0
                valid = 0
                continue
            code = ((code << 2) | b) & mask
            valid += 1
            if valid >= k:
                counts[code] += 1.0
    tot = counts.sum()
    if tot <= 0:
        return np.full(4 ** k, 1.0 / (4 ** k), dtype=np.float64)
    return counts / tot


def jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)

    def kl(a, b):
        mk = a > 0
        return float(np.sum(a[mk] * np.log2(a[mk] / np.maximum(b[mk], 1e-30))))

    return 0.5 * (kl(p, m) + kl(q, m))


def window_features(seq: str, prompt_gc: float) -> dict:
    """White-box biological, coding, repeat-length, repeat-spacing, and complexity features on a 512-bp window."""
    su = seq.upper()
    n = len(su)
    valid_acgt = sum(1 for c in su if c in ACGT_SET) / max(n, 1)
    clean = "".join(c for c in su if c in ACGT_SET)
    nc = len(clean)
    gc = (clean.count("G") + clean.count("C")) / max(nc, 1)
    gc_abs_err = abs(gc - prompt_gc)

    # Reading-frame stop asymmetry & longest stop-free ORF fraction across all 6 frames
    rc = clean.translate(REV_COMP)[::-1]
    longest_orf = 0
    frame_stop_rates = []
    for strand in (clean, rc):
        for frame in range(3):
            codons = [strand[i : i + 3] for i in range(frame, nc - 2, 3)]
            n_cod = len(codons)
            if n_cod == 0:
                frame_stop_rates.append(0.0)
                continue
            n_stops = sum(1 for c in codons if c in STOPS)
            frame_stop_rates.append(n_stops / n_cod)
            run_start = 0
            for ci, c in enumerate(codons):
                if c in STOPS:
                    run_bp = (ci - run_start) * 3
                    if run_bp > longest_orf:
                        longest_orf = run_bp
                    run_start = ci + 1
            run_bp = (n_cod - run_start) * 3
            if run_bp > longest_orf:
                longest_orf = run_bp

    fwd = sorted(frame_stop_rates[:3])
    rev = sorted(frame_stop_rates[3:])
    stop_asym = max(0.5 * (fwd[1] + fwd[2]) - fwd[0], 0.5 * (rev[1] + rev[2]) - rev[0])

    # Homopolymer repeat lengths: mean run >= 4 bp, max run length, fraction in runs >= 6 bp
    run_lens = []
    homo6_bases = 0
    i = 0
    while i < nc:
        j = i + 1
        while j < nc and clean[j] == clean[i]:
            j += 1
        rlen = j - i
        run_lens.append(rlen)
        if rlen >= 6:
            homo6_bases += rlen
        i = j
    max_homo = max(run_lens) if run_lens else 0
    mean_homo_ge4 = float(np.mean([r for r in run_lens if r >= 4])) if any(r >= 4 for r in run_lens) else 0.0
    homo6_rate = homo6_bases / max(nc, 1)

    # Exact k=8 repeat density & inter-repeat spacing (matches proposal's repeat lengths and spacing!)
    k_rep = 8
    pos_map = collections.defaultdict(list)
    for idx in range(max(0, nc - k_rep + 1)):
        pos_map[clean[idx : idx + k_rep]].append(idx)
    total_k = max(nc - k_rep + 1, 1)
    repeated_occ = 0
    spacings = []
    for positions in pos_map.values():
        if len(positions) >= 2:
            repeated_occ += len(positions)
            for a, b in zip(positions[:-1], positions[1:]):
                spacings.append(b - a)
    repeat_k8_density = repeated_occ / total_k
    repeat_k8_mean_spacing = float(np.mean(spacings)) if spacings else float(nc)

    # 4-mer Shannon entropy & zlib compression ratio
    p4 = kmer_distribution([clean], 4)
    p4_nz = p4[p4 > 0]
    kmer4_ent = float(-np.sum(p4_nz * np.log2(p4_nz)))
    zratio = len(zlib.compress(su.encode("ascii"), level=6)) / max(len(su), 1)

    return {
        "valid_acgt": float(valid_acgt),
        "gc": float(gc),
        "gc_abs_err": float(gc_abs_err),
        "longest_orf_frac": float(longest_orf / max(nc, 1)),
        "frame_stop_asym": float(stop_asym),
        "homo6_rate": float(homo6_rate),
        "max_homo_len": float(max_homo),
        "mean_homo_ge4": float(mean_homo_ge4),
        "repeat_k8_density": float(repeat_k8_density),
        "repeat_k8_mean_spacing": float(repeat_k8_mean_spacing),
        "kmer4_entropy": float(kmer4_ent),
        "zlib_ratio": float(zratio),
    }


SCORE_FEATURES = [
    "gc_abs_err",
    "longest_orf_frac",
    "frame_stop_asym",
    "homo6_rate",
    "max_homo_len",
    "repeat_k8_density",
    "repeat_k8_mean_spacing",
    "kmer4_entropy",
    "zlib_ratio",
]


def summarize_window_set(
    seqs: list[str],
    prompt_gcs: list[float],
    ref_seqs: list[str],
    cal_stats: dict,
) -> dict:
    per = [window_features(s, pgc) for s, pgc in zip(seqs, prompt_gcs)]
    ref_per = [window_features(s, pgc) for s, pgc in zip(ref_seqs, prompt_gcs)]
    gen_gcs = np.array([m["gc"] for m in per], dtype=np.float64)
    pr_gcs = np.array(prompt_gcs, dtype=np.float64)
    gc_corr = float(np.corrcoef(pr_gcs, gen_gcs)[0, 1]) if gen_gcs.std() > 1e-12 else 0.0

    p3 = kmer_distribution(seqs, 3)
    p6 = kmer_distribution(seqs, 6)
    ref_p3 = kmer_distribution(ref_seqs, 3)
    ref_p6 = kmer_distribution(ref_seqs, 6)

    means = {k: float(np.mean([m[k] for m in per])) for k in per[0]}
    ref_means = {k: float(np.mean([m[k] for m in ref_per])) for k in ref_per[0]}

    # Standardized Structure Retention Gap z_f = |mean_gen - mean_nat| / std_nat (0 = identical to natural)
    z_by_feat = {}
    for k in SCORE_FEATURES:
        sd = max(cal_stats[k]["std"], 1e-9)
        z_by_feat[k] = float(abs(means[k] - ref_means[k]) / sd)
    structure_gap_score = float(np.mean(list(z_by_feat.values())))

    return {
        "n_windows": len(seqs),
        "gc_corr_with_prompt": gc_corr,
        "kmer3_jsd_bits": jsd_bits(p3, ref_p3),
        "kmer6_jsd_bits": jsd_bits(p6, ref_p6),
        "means": means,
        "natural_means": ref_means,
        "z_gaps": z_by_feat,
        "structure_gap_score": structure_gap_score,
    }


def compute_calibration_and_control(cal_rows: list[dict]) -> dict:
    """Compute natural window-to-window feature stds and validate composition-preserving repeat perturbation."""
    cal_windows = []
    cal_pgcs = []
    for r in cal_rows:
        nat = r["natural_3072"]
        for b in range(6):
            cal_windows.append(nat[b * 512 : (b + 1) * 512])
            cal_pgcs.append(r["prompt_gc"])

    per = [window_features(w, pgc) for w, pgc in zip(cal_windows, cal_pgcs)]
    cal_stats = {}
    for k in SCORE_FEATURES:
        arr = np.array([m[k] for m in per], dtype=np.float64)
        cal_stats[k] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1))}

    # Control validation (proposal §3): create composition-preserving repeat perturbations on natural 512-bp windows
    # Take first 64 natural windows (W1 of cal_rows) and replace 20% of bases with exact GC-matched tandem 8-mer repeats
    rng = random.Random(6200)
    orig_w = [r["natural_3072"][:512] for r in cal_rows]
    orig_pgcs = [r["prompt_gc"] for r in cal_rows]
    pert_w = []
    for w in orig_w:
        # Take a 16-bp slice from the window, repeat it 6 times (96 bp), and shuffle remaining chars to preserve exact base counts!
        motif = w[100:116]
        repeat_block = motif * 6
        # Preserve exact global A/C/G/T counts by taking remaining counts from w
        rem = collections.Counter(w) - collections.Counter(repeat_block)
        if all(v >= 0 for v in rem.values()):
            pool = list("".join(ch * cnt for ch, cnt in sorted(rem.items())))
            rng.shuffle(pool)
            left = "".join(pool[:200])
            right = "".join(pool[200:])
            pw = left + repeat_block + right
            assert len(pw) == 512 and collections.Counter(pw) == collections.Counter(w)
        else:
            pw = w[:100] + (w[100:108] * 12) + w[196:]
        pert_w.append(pw)

    ctrl_natural = summarize_window_set(orig_w, orig_pgcs, orig_w, cal_stats)
    ctrl_perturbed = summarize_window_set(pert_w, orig_pgcs, orig_w, cal_stats)
    return {
        "calibration_feature_stats": cal_stats,
        "control_validation": {
            "description": "Composition-preserving repeat perturbation (exact same A/C/G/T counts, injected tandem 16-bp repeat)",
            "natural_self_gap": ctrl_natural["structure_gap_score"],
            "perturbed_gap": ctrl_perturbed["structure_gap_score"],
            "gc_diff": abs(ctrl_perturbed["means"]["gc"] - ctrl_natural["means"]["gc"]),
            "repeat_k8_density_natural": ctrl_natural["means"]["repeat_k8_density"],
            "repeat_k8_density_perturbed": ctrl_perturbed["means"]["repeat_k8_density"],
            "perturbed_z_gaps": ctrl_perturbed["z_gaps"],
        },
    }


def generate_batch_continuations(
    engine,
    prefixes: list[str],
    gen_len: int,
    seed_offset: int,
    tag: str,
) -> tuple[list[str], int]:
    """Autoregressively sample gen_len bases for each prefix at T=1.0, full-vocab, batch_size=32 with OOM fallback."""
    t0 = time.time()
    hooks = []
    for mod in engine.module.modules():
        if mod.__class__.__name__ in ("RowParallelLinear", "ColumnParallelLinear"):
            hooks.append(
                mod.register_forward_pre_hook(
                    lambda _m, inp: (inp[0].contiguous(),) + inp[1:]
                    if (inp and isinstance(inp[0], torch.Tensor) and not inp[0].is_contiguous())
                    else inp
                )
            )
    batch_size = 32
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
                        probs = F.softmax(z[:, cur_pos - 1, :].float(), dim=-1)
                        next_toks = torch.empty(cur_bs, device="cuda", dtype=torch.long)
                        for j in range(cur_bs):
                            next_toks[j] = torch.multinomial(probs[j], num_samples=1, generator=gens[j])[0]
                        buf[:, cur_pos] = next_toks
                        if (step + 1) % 512 == 0 or (step + 1) == gen_len:
                            print(
                                f"GEN {tag} batch={start_idx}..{start_idx + cur_bs - 1} step={step + 1}/{gen_len} elapsed={time.time() - t0:.1f}s",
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
                    print(f"OOM {tag} at bs={cur_bs}, retrying with batch_size={batch_size}", flush=True)
                else:
                    raise
    finally:
        for h in hooks:
            h.remove()
    assert len(outputs) == len(prefixes)
    return outputs, batch_size


def load_or_generate(engine, dest: Path, fname: str, prompts: list[dict], prefixes: list[str], gen_len: int, seed_offset: int, mh: str) -> list[str]:
    path = dest / fname
    if path.exists():
        rows = ref.rows(path)
        if len(rows) == len(prompts) and all(r.get("manifest_sha256") == mh and len(r["generated"]) == gen_len for r in rows):
            print(f"REUSE {fname} ({len(rows)} sequences)", flush=True)
            return [r["generated"] for r in rows]
    gens, bs_used = generate_batch_continuations(engine, prefixes, gen_len, seed_offset, fname.replace(".jsonl", ""))
    recs = [
        {
            "prompt_idx": p["prompt_idx"],
            "genome": p["genome"],
            "gc_quartile": p["gc_quartile"],
            "prompt_gc": p["prompt_gc"],
            "prefix_len": len(pref),
            "gen_len": gen_len,
            "batch_size_used": bs_used,
            "generated": g,
            "manifest_sha256": mh,
        }
        for p, pref, g in zip(prompts, prefixes, gens)
    ]
    path.write_text("\n".join(json.dumps(r, allow_nan=False) for r in recs) + "\n")
    return gens


def main() -> None:
    manifest = read(OUT / "models.json")
    mh = sha(OUT / "models.json")
    data_manifest = read(DATA / "manifest.json")
    for fname, expected_h in data_manifest["files_sha256"].items():
        assert sha(DATA / fname) == expected_h, fname
    assert sha(ROOT / "data/gtdb-100m-v1/validation.jsonl") == data_manifest["source_validation_sha256"]

    model_id = os.environ["REALISM_MODEL_ID"]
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
    assert c.hidden_size == width and c.seq_length == 4096 and c.num_layers == layers
    c.load = None
    c.save = None
    initialize_megatron(global_config=c)
    torch.set_num_threads(4)

    if item["parameterization"] == "official_mup":
        assert c.use_mup
        family = read(ROOT / item["family_shapes"])
        setup = adapter.install(family)
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            engine, optimizer, _ = setup(global_config=c, use_cache=False, iteration=0)
    else:
        assert not getattr(c, "use_mup", False)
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
    assert model_state_hashes

    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        ckpt, client = engine.load_checkpoint(
            str(ROOT / item["checkpoint_dir"]),
            tag=f"global_step{step}",
            load_optimizer_states=False,
            load_lr_scheduler_states=False,
            load_module_strict=True,
        )
    assert ckpt and client["iteration"] == step
    engine.eval()
    before = ref.helpers.parameter_digest(engine.module)

    expected = read(ROOT / item["validation_endpoint"])["evaluation"]["records"][:8]
    panel8 = ref.rows(ROOT / "data/gtdb-100m-v1/validation.jsonl")[:8]
    replay = ref.frozen.evaluate(engine, panel8)
    engine.eval()
    diff = max(abs(a["nll_sum"] / a["tokens"] - b["nll_sum"] / b["tokens"]) for a, b in zip(expected, replay["records"]))
    assert diff <= 1e-6, ("Replay failed", model_id, diff)
    write(
        dest / "reload.json",
        {
            "model_id": model_id,
            "strict_module_reload": True,
            "validation_replay_max_difference": diff,
            "parameter_digest": before,
            "model_state_hashes": model_state_hashes,
            "manifest_sha256": mh,
        },
    )

    prompts = ref.rows(DATA / "prompts.jsonl")
    cal_rows = ref.rows(DATA / "natural-calibration.jsonl")
    cal_info = compute_calibration_and_control(cal_rows)
    cal_stats = cal_info["calibration_feature_stats"]

    # Causality & batch-consistency check in probability space
    s0, s1 = prompts[0]["prompt_512"], prompts[1]["prompt_512"]
    x1 = torch.ones((1, 4096), device="cuda", dtype=torch.long)
    x1[0, :512] = torch.tensor(list(s0.encode("ascii")), device="cuda")
    x1_alt = x1.clone()
    x1_alt[0, 512:] = 65
    pos1 = torch.arange(4096, device="cuda")[None, :]
    with torch.no_grad():
        o1 = engine((x1, pos1, None))
        z1 = (o1 if isinstance(o1, torch.Tensor) else o1[0])[0, 511].float()
        o1a = engine((x1_alt, pos1, None))
        z1a = (o1a if isinstance(o1a, torch.Tensor) else o1a[0])[0, 511].float()
    causal_diff = float((F.softmax(z1, dim=-1) - F.softmax(z1a, dim=-1)).abs().max().item())
    assert causal_diff < 1e-2, causal_diff

    runid = hashlib.sha256((STUDY + "/" + model_id + "/" + mh).encode()).hexdigest()[:16]
    run = wandb.init(
        entity="ksong_",
        project="dna-scaling",
        id=runid,
        name=f"realism-dist-{model_id}",
        group=STUDY,
        job_type="realism-distance-diagnosis",
        resume="allow",
        config={
            "model_id": model_id,
            "layers": layers,
            "width": width,
            "parameters": actual_params,
            "parameterization": item["parameterization"],
            "nominal_tokens": item["nominal_tokens"],
            "step": step,
            "manifest_sha256": mh,
        },
        settings=wandb.Settings(disable_code=True, disable_git=True, console="off"),
    )

    t0 = time.time()
    # Stage 2: 3,072-bp Distance-from-Prompt Generation
    gen_3072 = load_or_generate(
        engine, dest, "dist_3072.jsonl", prompts, [p["prompt_512"] for p in prompts], 3072, 1000, mh
    )
    # Stage 3: Controlled Diagnosis Conditions (target window = [2048:2560], 512 bp)
    diag_nat2048 = load_or_generate(
        engine, dest, "diag_nat2048.jsonl", prompts, [p["nat_prefix_2048"] for p in prompts], 512, 2000, mh
    )
    diag_nat512 = load_or_generate(
        engine, dest, "diag_nat512.jsonl", prompts, [p["nat_prefix_2048"][-512:] for p in prompts], 512, 3000, mh
    )
    diag_nat128 = load_or_generate(
        engine, dest, "diag_nat128.jsonl", prompts, [p["nat_prefix_2048"][-128:] for p in prompts], 512, 4000, mh
    )
    diag_nat32 = load_or_generate(
        engine, dest, "diag_nat32.jsonl", prompts, [p["nat_prefix_2048"][-32:] for p in prompts], 512, 5000, mh
    )

    after = ref.helpers.parameter_digest(engine.module)
    assert before == after
    for f, h in model_state_hashes.items():
        assert sha(ROOT / f) == h, f

    # Summarize 6 x 512-bp distance bins
    prompt_gcs = [p["prompt_gc"] for p in prompts]
    nat_3072 = [p["natural_3072"] for p in prompts]
    distance_bins = {}
    for b in range(6):
        lo, hi = b * 512, (b + 1) * 512
        gw = [g[lo:hi] for g in gen_3072]
        nw = [n[lo:hi] for n in nat_3072]
        distance_bins[f"W{b + 1}_{lo}_{hi}"] = summarize_window_set(gw, prompt_gcs, nw, cal_stats)

    # Summarize all 5 diagnosis conditions on target window W5 ([2048:2560])
    nat_w5 = [p["nat_target_512"] for p in prompts]
    gen_prefix_2048_w5 = [g[1536:2048] for g in gen_3072]  # 512 prompt + 1536 generated -> next 512 bp!
    diagnosis = {
        "gen_prefix_2048": summarize_window_set(gen_prefix_2048_w5, prompt_gcs, nat_w5, cal_stats),
        "nat_prefix_2048": summarize_window_set(diag_nat2048, prompt_gcs, nat_w5, cal_stats),
        "nat_prefix_512": summarize_window_set(diag_nat512, prompt_gcs, nat_w5, cal_stats),
        "nat_prefix_128": summarize_window_set(diag_nat128, prompt_gcs, nat_w5, cal_stats),
        "nat_prefix_32": summarize_window_set(diag_nat32, prompt_gcs, nat_w5, cal_stats),
    }

    summary = {
        "model_id": model_id,
        "layers": layers,
        "width": width,
        "parameters": actual_params,
        "parameterization": item["parameterization"],
        "nominal_tokens": item["nominal_tokens"],
        "step": step,
        "causal_check_prob_diff": causal_diff,
        "calibration_and_control": cal_info,
        "distance_bins": distance_bins,
        "diagnosis": diagnosis,
        "manifest_sha256": mh,
        "elapsed_seconds": time.time() - t0,
    }
    write(dest / "analysis.json", summary)
    write(
        dest / "complete.json",
        {
            "complete": True,
            "model_id": model_id,
            "strict_reload": True,
            "validation_replay_max_difference": diff,
            "parameters_unchanged": before == after,
            "manifest_sha256": mh,
            "elapsed_seconds": time.time() - t0,
            "w1_structure_gap": distance_bins["W1_0_512"]["structure_gap_score"],
            "w6_structure_gap": distance_bins["W6_2560_3072"]["structure_gap_score"],
            "diag_gen2048_gap": diagnosis["gen_prefix_2048"]["structure_gap_score"],
            "diag_nat2048_gap": diagnosis["nat_prefix_2048"]["structure_gap_score"],
            "diag_nat32_gap": diagnosis["nat_prefix_32"]["structure_gap_score"],
        },
    )
    run.summary.update(
        {
            "w1_gap": distance_bins["W1_0_512"]["structure_gap_score"],
            "w6_gap": distance_bins["W6_2560_3072"]["structure_gap_score"],
            "diag_gen2048_gap": diagnosis["gen_prefix_2048"]["structure_gap_score"],
            "diag_nat2048_gap": diagnosis["nat_prefix_2048"]["structure_gap_score"],
            "diag_nat32_gap": diagnosis["nat_prefix_32"]["structure_gap_score"],
        }
    )
    run.finish()
    torch.distributed.destroy_process_group()
    print(f"COMPLETE {model_id} elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
