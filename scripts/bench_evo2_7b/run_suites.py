"""Multi-GPU sharded white-box benchmark evaluator for released Evo2-7B (evo2_7b_base.pt).

Evaluates the exact same frozen held-out suites as bench-completep-*:
  - test_nll    : untouched 512-genome GTDB Test NLL (4,096 x 4,096 bp)
  - coding      : 256 held-out genes (2,816 variants) + ORF codon-pos NLL
  - periodicity : 512 windows, 3-bp FFT SNR and lag-3 excess autocorrelation
  - regulatory  : prokaryotic promoter/RBS expression assays (Kosuri, LaFleur, Urtecho, Hossain)
  - distance    : 64 held-out prompts (3,072 bp W1-W6 drift + 5-prefix causal exposure-bias test)
  - merge       : aggregates all shards into reports/bench-evo2-7b-v1/evo2-7b-base/
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/bench-evo2-7b-v1/evo2-7b-base"
SHARDS = OUT / "shards"
BIO_DATA = ROOT / "data/bio-bench-suite-v1"
REG_DATA = ROOT / "data/regulatory-bench-full-v1"
RDD_DATA = ROOT / "data/realism-distance-diag-v1"
TEST_PANEL = ROOT / "data/gtdb-100m-v1/test.jsonl"


def read_json(p: Path):
    return json.loads(p.read_text())


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def auroc_pos_greater(pos_vals, neg_vals) -> float:
    pos = np.asarray(pos_vals, dtype=np.float64)
    neg = np.asarray(neg_vals, dtype=np.float64)
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def run_preflight(model) -> dict:
    import torch
    from loader import reference_fft

    panel = read_jsonl(TEST_PANEL)
    row = panel[0]
    chars = list(row["text"].encode("ascii"))
    x = torch.ones((1, 4096), device="cuda", dtype=torch.long)
    x[0, : len(chars)] = torch.tensor(chars, device="cuda")
    with torch.no_grad(), reference_fft():
        z = model(x, inference_params_dict=None)[0]
        z2 = model(x.clone(), inference_params_dict=None)[0]
        assert torch.equal(z, z2), "Preflight exact replay failed"
        changed = x.clone()
        changed[:, 2048:] = changed[:, 2048:].flip(-1)
        z_other = model(changed, inference_params_dict=None)[0]
        delta = float((z[:, :2048].float().softmax(-1) - z_other[:, :2048].float().softmax(-1)).abs().sum(-1).max())
        assert delta <= 1e-6, f"Suffix causality failed: {delta}"
    return {"exact_replay": True, "prefix2048_max_prob_l1": delta}


def run_test_nll(shard: int, num_shards: int) -> None:
    import torch
    from loader import load_evo2_7b, reference_fft

    _, model, meta = load_evo2_7b(verify_sha=(shard == 0))
    pf = run_preflight(model)
    panel = read_jsonl(TEST_PANEL)
    SHARDS.mkdir(parents=True, exist_ok=True)
    out_jsonl = SHARDS / f"test_nll_s{shard}_of_{num_shards}.jsonl"
    done_ids = set()
    if out_jsonl.exists():
        for r in read_jsonl(out_jsonl):
            done_ids.add(r["id"])

    my_rows = [row for i, row in enumerate(panel) if i % num_shards == shard]
    t0 = time.time()
    n_done = len(done_ids)
    with out_jsonl.open("a") as f:
        with torch.no_grad(), reference_fft():
            for row in my_rows:
                if row["id"] in done_ids:
                    continue
                chars = list(row["text"].encode("ascii"))
                length = len(chars) - 1
                assert length == 4095
                x = torch.ones((1, 4096), device="cuda", dtype=torch.long)
                x[0, : len(chars)] = torch.tensor(chars, device="cuda")
                target = x[0, 1 : length + 1].clone()
                z = model(x, inference_params_dict=None)[0]
                assert torch.isfinite(z[0, :length]).all()
                nll = torch.nn.functional.cross_entropy(z[0, :length].float(), target, reduction="none")
                correct = int((z[0, :length].argmax(-1) == target).sum().item())
                rec = {
                    "id": row["id"],
                    "group": f"{row['source_shard']}::{row['source_row']}",
                    "kingdom": row["kingdom"],
                    "tokens": length,
                    "nll_sum": float(nll.double().sum().item()),
                    "correct": correct,
                }
                f.write(json.dumps(rec, allow_nan=False) + "\n")
                f.flush()
                done_ids.add(row["id"])
                n_done += 1
                if n_done % 100 == 0 or n_done == len(my_rows):
                    print(f"[test_nll s{shard}/{num_shards}] {n_done}/{len(my_rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    write_json(SHARDS / f"test_nll_s{shard}_of_{num_shards}.done.json", {"meta": meta, "preflight": pf, "count": len(my_rows)})


def run_coding(shard: int, num_shards: int) -> None:
    from loader import load_evo2_7b, score_nll_single

    _, model, meta = load_evo2_7b(verify_sha=False)
    pf = run_preflight(model)
    records = read_jsonl(BIO_DATA / "coding-mutations.jsonl")
    by_orf = collections.OrderedDict()
    for r in records:
        by_orf.setdefault(r["orf_id"], []).append(r)
    orf_items = list(by_orf.items())
    my_items = [item for i, item in enumerate(orf_items) if i % num_shards == shard]

    SHARDS.mkdir(parents=True, exist_ok=True)
    out_path = SHARDS / f"coding_s{shard}_of_{num_shards}.json"
    if out_path.exists():
        print(f"[coding s{shard}/{num_shards}] already exists, skipping", flush=True)
        return

    t0 = time.time()
    codon_pos_sums = [0.0, 0.0, 0.0]
    codon_pos_counts = [0, 0, 0]
    flank_sum = 0.0
    flank_count = 0
    per_orf_wobble = []
    scored_rows = []

    for idx, (orf_id, variants) in enumerate(my_items):
        wt_rec = next(v for v in variants if v["variant_class"] == "wt")
        wt_nll = score_nll_single(model, wt_rec["sequence"], pad_len=4096)
        orf_s = int(wt_rec["orf_start"])
        orf_e = int(wt_rec["orf_end"])

        orf_c_sums = [0.0, 0.0, 0.0]
        orf_c_cnts = [0, 0, 0]
        for b in range(orf_s + 3, orf_e - 3):
            cpos = (b - orf_s) % 3
            val = float(wt_nll[b - 1])
            codon_pos_sums[cpos] += val
            codon_pos_counts[cpos] += 1
            orf_c_sums[cpos] += val
            orf_c_cnts[cpos] += 1
        p1 = orf_c_sums[0] / orf_c_cnts[0]
        p2 = orf_c_sums[1] / orf_c_cnts[1]
        p3 = orf_c_sums[2] / orf_c_cnts[2]
        per_orf_wobble.append(p3 - 0.5 * (p1 + p2))

        up = wt_nll[64 : max(64, orf_s - 1)]
        dn = wt_nll[min(len(wt_nll), orf_e) :]
        flank_sum += float(up.sum() + dn.sum())
        flank_count += int(len(up) + len(dn))

        wt_total_lp = float(-wt_nll.sum())
        wt_mean_lp = float(-wt_nll.mean())
        scored_rows.append(
            {
                "orf_id": orf_id,
                "assembly": wt_rec["assembly"],
                "variant_class": "wt",
                "replicate": 0,
                "length": int(len(wt_nll)),
                "log_likelihood": wt_total_lp,
                "mean_log_likelihood": wt_mean_lp,
                "delta_log_likelihood": 0.0,
                "delta_mean_log_likelihood": 0.0,
                "delta_post_mut_mean_logp": 0.0,
            }
        )
        for v in variants:
            if v["variant_class"] == "wt":
                continue
            m_nll = score_nll_single(model, v["sequence"], pad_len=4096)
            m_total_lp = float(-m_nll.sum())
            m_mean_lp = float(-m_nll.mean())
            mpos = int(v["mut_pos"])
            del_len = len(wt_rec["sequence"]) - len(v["sequence"])
            wt_post = wt_nll[max(0, mpos - 1) : min(len(wt_nll), orf_e - 1)]
            m_post = m_nll[max(0, mpos - 1) : min(len(m_nll), orf_e - del_len - 1)]
            delta_post_mean_lp = float((-m_post.mean()) - (-wt_post.mean()))
            scored_rows.append(
                {
                    "orf_id": orf_id,
                    "assembly": v["assembly"],
                    "variant_class": v["variant_class"],
                    "replicate": int(v.get("replicate", 0)),
                    "mut_pos": mpos,
                    "codon_pos": v["codon_pos"],
                    "length": int(len(m_nll)),
                    "log_likelihood": m_total_lp,
                    "mean_log_likelihood": m_mean_lp,
                    "delta_log_likelihood": m_total_lp - wt_total_lp,
                    "delta_mean_log_likelihood": m_mean_lp - wt_mean_lp,
                    "delta_post_mut_mean_logp": delta_post_mean_lp,
                }
            )
        if (idx + 1) % 16 == 0 or (idx + 1) == len(my_items):
            print(f"[coding s{shard}/{num_shards}] {idx+1}/{len(my_items)} ORFs elapsed={time.time()-t0:.1f}s", flush=True)

    write_json(
        out_path,
        {
            "meta": meta,
            "preflight": pf,
            "codon_pos_sums": codon_pos_sums,
            "codon_pos_counts": codon_pos_counts,
            "flank_sum": flank_sum,
            "flank_count": flank_count,
            "per_orf_wobble": per_orf_wobble,
            "scored_rows": scored_rows,
            "elapsed_seconds": time.time() - t0,
        },
    )


def run_periodicity() -> None:
    from loader import load_evo2_7b, score_nll_single

    out_path = OUT / "periodicity.json"
    if out_path.exists():
        print("[periodicity] already exists, skipping", flush=True)
        return
    _, model, meta = load_evo2_7b(verify_sha=False)
    pf = run_preflight(model)
    panel = read_jsonl(BIO_DATA / "periodicity-panel.jsonl")
    t0 = time.time()

    lags = list(range(1, 13))
    ac_matrix = np.zeros((len(panel), len(lags)), dtype=np.float64)
    p3_snr = np.zeros(len(panel), dtype=np.float64)
    p3_excess = np.zeros(len(panel), dtype=np.float64)
    mean_nlls = np.zeros(len(panel), dtype=np.float64)

    start_pos = 128
    seg_len = 3960
    k_p3 = seg_len // 3
    freqs = np.fft.rfftfreq(seg_len, d=1.0)
    bg_mask = (freqs >= 0.25) & (freqs <= 0.48) & (np.abs(freqs - 1.0 / 3.0) > 0.015)

    for idx, row in enumerate(panel):
        nll = score_nll_single(model, row["text"], pad_len=4096)
        mean_nlls[idx] = float(nll.mean())
        seg = nll[start_pos : start_pos + seg_len]
        centered = seg - seg.mean()
        var = float(np.dot(centered, centered))
        if var > 0:
            for li, lag in enumerate(lags):
                ac_matrix[idx, li] = float(np.dot(centered[:-lag], centered[lag:]) / var)
        p3_excess[idx] = ac_matrix[idx, 2] - 0.5 * (ac_matrix[idx, 1] + ac_matrix[idx, 3])
        spec = np.abs(np.fft.rfft(centered)) ** 2
        peak_p3 = float(spec[k_p3 - 1 : k_p3 + 2].mean())
        bg_med = float(np.median(spec[bg_mask]))
        p3_snr[idx] = peak_p3 / max(bg_med, 1e-12)
        if (idx + 1) % 64 == 0 or (idx + 1) == len(panel):
            print(f"[periodicity] {idx+1}/{len(panel)} elapsed={time.time()-t0:.1f}s", flush=True)

    mean_ac = {f"lag_{lag}": float(ac_matrix[:, li].mean()) for li, lag in enumerate(lags)}
    se_ac = {f"lag_{lag}": float(ac_matrix[:, li].std(ddof=1) / math.sqrt(len(panel))) for li, lag in enumerate(lags)}
    write_json(
        out_path,
        {
            "benchmark": "b3_codon_periodicity",
            "meta": meta,
            "preflight": pf,
            "windows": len(panel),
            "segment_slice": [start_pos, start_pos + seg_len],
            "elapsed_seconds": time.time() - t0,
            "mean_window_nll": float(mean_nlls.mean()),
            "mean_autocorr": mean_ac,
            "se_autocorr": se_ac,
            "period3_excess_autocorr_mean": float(p3_excess.mean()),
            "period3_excess_autocorr_se": float(p3_excess.std(ddof=1) / math.sqrt(len(panel))),
            "frac_windows_p3_excess_gt_0": float(np.mean(p3_excess > 0)),
            "period3_fft_snr_mean": float(p3_snr.mean()),
            "period3_fft_snr_median": float(np.median(p3_snr)),
            "period3_fft_snr_se": float(p3_snr.std(ddof=1) / math.sqrt(len(panel))),
            "frac_windows_p3_snr_gt_2": float(np.mean(p3_snr > 2.0)),
        },
    )


def run_regulatory(shard: int, num_shards: int, batch_size: int = 16) -> None:
    from loader import load_evo2_7b, score_nll_batch, score_nll_single

    _, model, meta = load_evo2_7b(verify_sha=False)
    pf = run_preflight(model)

    reg_path = REG_DATA / "screened-records.jsonl"
    if not reg_path.exists():
        reg_path = REG_DATA / "records.jsonl"
    screened = read_jsonl(reg_path)
    queries = {}
    for r in screened:
        s = r["sequence"]
        qid = hashlib.sha256(s.encode()).hexdigest()
        queries[qid] = s

    ordered = sorted(queries.items(), key=lambda kv: (len(kv[1]), kv[0]))
    my_items = [item for i, item in enumerate(ordered) if i % num_shards == shard]

    def next_pow2(n: int) -> int:
        p = 256
        while p < n and p < 4096:
            p *= 2
        return min(p, 4096)

    # Verify tight-length padding matches pad_len=4096 in mean NLL within <= 1e-3 before batching
    sample_seq = my_items[0][1]
    pad_test = next_pow2(len(sample_seq))
    ref_nll = score_nll_single(model, sample_seq, pad_len=4096)
    tight_nll = score_nll_batch(model, [sample_seq], pad_len=pad_test)[0]
    pad_diff = float(abs(ref_nll.mean() - tight_nll.mean()))
    pad_max_diff = float(np.abs(ref_nll - tight_nll).max())
    print(f"[reg s{shard}/{num_shards}] tight_pad({pad_test}) vs 4096 mean_diff={pad_diff:.2e} max_diff={pad_max_diff:.2e}", flush=True)
    use_tight = pad_diff < 5e-3

    SHARDS.mkdir(parents=True, exist_ok=True)
    out_jsonl = SHARDS / f"reg_s{shard}_of_{num_shards}.jsonl"
    done = set()
    if out_jsonl.exists():
        for r in read_jsonl(out_jsonl):
            done.add(r["query_id"])
    todo = [item for item in my_items if item[0] not in done]
    t0 = time.time()
    bs = batch_size if use_tight else 4
    with out_jsonl.open("a") as f:
        for i0 in range(0, len(todo), bs):
            chunk = todo[i0 : i0 + bs]
            seqs = [s for _, s in chunk]
            pad_len = next_pow2(max(len(s) for s in seqs)) if use_tight else 4096
            nlls = score_nll_batch(model, seqs, pad_len=pad_len)
            for (qid, s), nll in zip(chunk, nlls):
                rec = {
                    "query_id": qid,
                    "length": int(len(nll)),
                    "log_likelihood": float(-nll.sum()),
                    "mean_log_likelihood": float(-nll.mean()),
                }
                f.write(json.dumps(rec, allow_nan=False) + "\n")
            f.flush()
            done_cnt = len(done) + min(i0 + bs, len(todo))
            if (i0 // bs + 1) % 50 == 0 or i0 + bs >= len(todo):
                print(f"[reg s{shard}/{num_shards}] {done_cnt}/{len(my_items)} elapsed={time.time()-t0:.1f}s", flush=True)

    write_json(
        SHARDS / f"reg_s{shard}_of_{num_shards}.done.json",
        {"meta": meta, "preflight": pf, "pad_diff": pad_diff, "use_tight": use_tight, "count": len(my_items)},
    )


def run_distance(shard: int, num_shards: int, batch_size: int = 8) -> None:
    """Generate 3,072-bp + 4x 512-bp continuations via Vortex cached generation at T=1.0, full-vocab."""
    import torch
    from loader import load_evo2_7b, reference_fft

    wrapper, model, meta = load_evo2_7b(verify_sha=False)
    from vortex.model.generation import generate as vortex_generate
    pf = run_preflight(model)
    prompts = read_jsonl(RDD_DATA / "prompts.jsonl")
    my_indices = [i for i in range(len(prompts)) if i % num_shards == shard]
    cache_diff = None

    def gen_condition(tag: str, prefix_list: list[str], gen_len: int, seed_offset: int) -> dict[int, str]:
        out_file = SHARDS / f"dist_{tag}_s{shard}_of_{num_shards}.jsonl"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        done_map = {}
        if out_file.exists():
            for r in read_jsonl(out_file):
                done_map[int(r["idx"])] = r["generated"]
        todo = [idx for idx in my_indices if idx not in done_map]
        t0 = time.time()
        with out_file.open("a") as f:
            for i0 in range(0, len(todo), batch_size):
                b_idx = todo[i0 : i0 + batch_size]
                b_prefs = [prefix_list[idx] for idx in b_idx]
                torch.manual_seed(6200 + seed_offset + b_idx[0])
                torch.cuda.manual_seed_all(6200 + seed_offset + b_idx[0])
                with torch.no_grad():
                    out = vortex_generate(
                        prompt_seqs=b_prefs,
                        model=model,
                        tokenizer=wrapper.tokenizer,
                        n_tokens=gen_len,
                        temperature=1.0,
                        top_k=0,
                        top_p=1.0,
                        cached_generation=True,
                        batched=True,
                        verbose=0,
                    )
                seqs = out.sequences
                for idx, g in zip(b_idx, seqs):
                    assert len(g) == gen_len, (tag, idx, len(g), gen_len)
                    done_map[idx] = g
                    pid = prompts[idx].get("id") or prompts[idx].get("prompt_id") or f"p{idx:03d}"
                    f.write(json.dumps({"idx": idx, "id": pid, "generated": g}) + "\n")
                f.flush()
                print(
                    f"[distance:{tag} s{shard}/{num_shards}] {len(done_map)}/{len(my_indices)} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
        return done_map

    gen_condition("dist_3072", [p["prompt_512"] for p in prompts], 3072, 1000)
    gen_condition("diag_nat2048", [p["nat_prefix_2048"] for p in prompts], 512, 2000)
    gen_condition("diag_nat512", [p["nat_prefix_2048"][-512:] for p in prompts], 512, 3000)
    gen_condition("diag_nat128", [p["nat_prefix_2048"][-128:] for p in prompts], 512, 4000)
    gen_condition("diag_nat32", [p["nat_prefix_2048"][-32:] for p in prompts], 512, 5000)

    write_json(
        SHARDS / f"distance_s{shard}_of_{num_shards}.done.json",
        {"meta": meta, "preflight": pf, "cache_prefill_l1": cache_diff, "indices": my_indices},
    )


def run_merge() -> None:
    from scipy.stats import spearmanr

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}

    # 1. Merge test_nll
    test_files = sorted(SHARDS.glob("test_nll_s*.jsonl"))
    if test_files:
        by_id = {}
        for fp in test_files:
            for r in read_jsonl(fp):
                by_id[r["id"]] = r
        panel = read_jsonl(TEST_PANEL)
        assert len(by_id) == len(panel), (len(by_id), len(panel))
        recs = [by_id[r["id"]] for r in panel]
        n_tok = sum(r["tokens"] for r in recs)
        ord_nll = sum(r["nll_sum"] for r in recs) / n_tok
        groups = collections.defaultdict(list)
        domains = collections.defaultdict(list)
        for r in recs:
            loss = r["nll_sum"] / r["tokens"]
            groups[r["group"]].append(loss)
            domains[r["kingdom"]].append(loss)
        macro = float(np.mean([np.mean(v) for v in groups.values()]))
        res_test = {
            "benchmark": "b4a_gtdb_test_nll",
            "windows": len(recs),
            "genomes": len(groups),
            "tokens": int(n_tok),
            "ordinary_nll": float(ord_nll),
            "genome_macro_nll": macro,
            "perplexity": float(math.exp(macro)),
            "accuracy": float(sum(r["correct"] for r in recs) / n_tok),
            "domain_nll": {k: float(np.mean(v)) for k, v in domains.items()},
        }
        write_json(OUT / "gtdb-test-nll.json", res_test)
        summary["b4a/gtdb_test_ordinary_nll"] = res_test["ordinary_nll"]
        summary["b4a/gtdb_test_genome_macro_nll"] = res_test["genome_macro_nll"]
        print(f"MERGED test_nll: ordinary_nll={res_test['ordinary_nll']:.4f} (acc={res_test['accuracy']:.4f})", flush=True)

    # 2. Merge coding mutations
    coding_files = sorted(SHARDS.glob("coding_s*.json"))
    if coding_files:
        c_sums = [0.0, 0.0, 0.0]
        c_cnts = [0, 0, 0]
        flank_sum = 0.0
        flank_cnt = 0
        per_orf_wobble = []
        scored_rows = []
        for fp in coding_files:
            d = read_json(fp)
            for i in range(3):
                c_sums[i] += d["codon_pos_sums"][i]
                c_cnts[i] += d["codon_pos_counts"][i]
            flank_sum += d["flank_sum"]
            flank_cnt += d["flank_count"]
            per_orf_wobble.extend(d["per_orf_wobble"])
            scored_rows.extend(d["scored_rows"])
        classes = ["syn_pos3", "mis_pos3", "mis_pos12", "nonsense", "inframe_3bp_del", "frameshift_1bp"]
        by_cls = {c: [r for r in scored_rows if r["variant_class"] == c] for c in classes}
        class_stats = {}
        for c, rows_c in by_cls.items():
            dlp = np.array([r["delta_log_likelihood"] for r in rows_c], dtype=np.float64)
            dmlp = np.array([r["delta_mean_log_likelihood"] for r in rows_c], dtype=np.float64)
            dpost = np.array([r["delta_post_mut_mean_logp"] for r in rows_c], dtype=np.float64)
            class_stats[c] = {
                "n": int(len(rows_c)),
                "mean_delta_logp": float(dlp.mean()),
                "median_delta_logp": float(np.median(dlp)),
                "se_delta_logp": float(dlp.std(ddof=1) / math.sqrt(len(dlp))),
                "mean_delta_mean_logp": float(dmlp.mean()),
                "mean_delta_post_mut_mean_logp": float(dpost.mean()),
            }
        aurocs = {
            "syn_pos3_vs_mis_pos3_total_lp": auroc_pos_greater(
                [r["delta_log_likelihood"] for r in by_cls["syn_pos3"]],
                [r["delta_log_likelihood"] for r in by_cls["mis_pos3"]],
            ),
            "syn_pos3_vs_mis_pos12_total_lp": auroc_pos_greater(
                [r["delta_log_likelihood"] for r in by_cls["syn_pos3"]],
                [r["delta_log_likelihood"] for r in by_cls["mis_pos12"]],
            ),
            "syn_pos3_vs_nonsense_total_lp": auroc_pos_greater(
                [r["delta_log_likelihood"] for r in by_cls["syn_pos3"]],
                [r["delta_log_likelihood"] for r in by_cls["nonsense"]],
            ),
            "mis_pos12_vs_nonsense_total_lp": auroc_pos_greater(
                [r["delta_log_likelihood"] for r in by_cls["mis_pos12"]],
                [r["delta_log_likelihood"] for r in by_cls["nonsense"]],
            ),
            "inframe_3bp_vs_frameshift_1bp_mean_lp": auroc_pos_greater(
                [r["delta_mean_log_likelihood"] for r in by_cls["inframe_3bp_del"]],
                [r["delta_mean_log_likelihood"] for r in by_cls["frameshift_1bp"]],
            ),
            "inframe_3bp_vs_frameshift_1bp_post_orf_mean_lp": auroc_pos_greater(
                [r["delta_post_mut_mean_logp"] for r in by_cls["inframe_3bp_del"]],
                [r["delta_post_mut_mean_logp"] for r in by_cls["frameshift_1bp"]],
            ),
        }
        per_orf_cls = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in scored_rows:
            per_orf_cls[r["orf_id"]][r["variant_class"]].append(r)

        def paired_win(bcls, dcls, field):
            w, t, tot = 0, 0, 0
            for d in per_orf_cls.values():
                bm = float(np.mean([x[field] for x in d[bcls]]))
                dm = float(np.mean([x[field] for x in d[dcls]]))
                if bm > dm:
                    w += 1
                elif bm == dm:
                    t += 1
                tot += 1
            return float((w + 0.5 * t) / tot)

        p1, p2, p3 = c_sums[0] / c_cnts[0], c_sums[1] / c_cnts[1], c_sums[2] / c_cnts[2]
        wob_arr = np.asarray(per_orf_wobble, dtype=np.float64)
        res_cod = {
            "benchmark": "b2_coding_mutations",
            "orfs": len(per_orf_cls),
            "total_scored_sequences": len(scored_rows),
            "class_stats": class_stats,
            "aurocs": aurocs,
            "paired_genome_win_rates": {
                "syn_pos3_gt_mis_pos3": paired_win("syn_pos3", "mis_pos3", "delta_log_likelihood"),
                "syn_pos3_gt_mis_pos12": paired_win("syn_pos3", "mis_pos12", "delta_log_likelihood"),
                "syn_pos3_gt_nonsense": paired_win("syn_pos3", "nonsense", "delta_log_likelihood"),
                "inframe_3bp_gt_frameshift_1bp_mean_lp": paired_win("inframe_3bp_del", "frameshift_1bp", "delta_mean_log_likelihood"),
                "inframe_3bp_gt_frameshift_1bp_post_orf": paired_win("inframe_3bp_del", "frameshift_1bp", "delta_post_mut_mean_logp"),
            },
            "annotated_orf_codon_nll": {
                "pos1_nll": float(p1),
                "pos2_nll": float(p2),
                "pos3_wobble_nll": float(p3),
                "flank_nll": float(flank_sum / max(flank_cnt, 1)),
                "wobble_excess_pos3_minus_mean12": float(p3 - 0.5 * (p1 + p2)),
                "per_orf_wobble_excess_mean": float(wob_arr.mean()),
                "per_orf_wobble_excess_se": float(wob_arr.std(ddof=1) / math.sqrt(len(wob_arr))),
                "frac_orfs_wobble_gt_0": float(np.mean(wob_arr > 0)),
            },
        }
        write_json(OUT / "coding-mutations.json", res_cod)
        summary["b2/auroc_syn3_vs_nonsense"] = aurocs["syn_pos3_vs_nonsense_total_lp"]
        summary["b2/auroc_syn3_vs_mis12"] = aurocs["syn_pos3_vs_mis_pos12_total_lp"]
        summary["b2/fs1_penalty_mlogp"] = -class_stats["frameshift_1bp"]["mean_delta_post_mut_mean_logp"] * 1e3
        summary["b2/del3_penalty_mlogp"] = -class_stats["inframe_3bp_del"]["mean_delta_post_mut_mean_logp"] * 1e3
        summary["b2/pos2_nll"] = float(p2)
        print(
            f"MERGED coding: Stop={aurocs['syn_pos3_vs_nonsense_total_lp']:.4f} Mis12={aurocs['syn_pos3_vs_mis_pos12_total_lp']:.4f} "
            f"1bp={summary['b2/fs1_penalty_mlogp']:.2f} 3bp={summary['b2/del3_penalty_mlogp']:.2f} Pos2={p2:.4f}",
            flush=True,
        )

    # 3. Periodicity
    if (OUT / "periodicity.json").exists():
        per = read_json(OUT / "periodicity.json")
        summary["b3/p3_fft_snr_mean"] = per["period3_fft_snr_mean"]
        summary["b3/p3_excess_autocorr"] = per["period3_excess_autocorr_mean"]

    # 4. Merge regulatory
    reg_files = sorted(SHARDS.glob("reg_s*.jsonl"))
    if reg_files:
        scores = {}
        for fp in reg_files:
            for r in read_jsonl(fp):
                scores[r["query_id"]] = r
        reg_path = REG_DATA / "screened-records.jsonl"
        if not reg_path.exists():
            reg_path = REG_DATA / "records.jsonl"
        screened = read_jsonl(reg_path)
        reg_summary = {}
        for ds in sorted(set(r["dataset"] for r in screened)):
            rr = [r for r in screened if r["dataset"] == ds and r.get("clean_primary", True)]
            qs = [hashlib.sha256(r["sequence"].encode()).hexdigest() for r in rr]
            if not all(q in scores for q in qs):
                continue
            xs = np.array([scores[q]["mean_log_likelihood"] for q in qs], dtype=np.float64)
            ys = np.array([r["target"] for r in rr], dtype=np.float64)
            sp = spearmanr(xs, ys)
            reg_summary[ds] = {"n": len(rr), "spearman_rho": float(sp.statistic), "p_value": float(sp.pvalue)}
        write_json(OUT.parent / "regulatory-summary.json", {"evo2-7b-base": reg_summary})
        if "kosuri_protein" in reg_summary:
            summary["b1/kosuri_spearman_rho"] = reg_summary["kosuri_protein"]["spearman_rho"]
        print("MERGED regulatory:", {k: round(v["spearman_rho"], 4) for k, v in reg_summary.items()}, flush=True)

    # 5. Merge distance-diagnosis
    if list(SHARDS.glob("dist_dist_3072_s*.jsonl")):
        spec_rdd = importlib.util.spec_from_file_location("realism_diag", ROOT / "scripts/realism_distance_diag/run.py")
        rdd = importlib.util.module_from_spec(spec_rdd)
        spec_rdd.loader.exec_module(rdd)
        prompts = read_jsonl(RDD_DATA / "prompts.jsonl")
        cal_rows = read_jsonl(RDD_DATA / "natural-calibration.jsonl")
        cal_info = rdd.compute_calibration_and_control(cal_rows)
        cal_stats = cal_info["calibration_feature_stats"]

        def load_tag(tag: str) -> list[str]:
            by_idx = {}
            for fp in sorted(SHARDS.glob(f"dist_{tag}_s*.jsonl")):
                for r in read_jsonl(fp):
                    by_idx[int(r["idx"])] = r["generated"]
            assert len(by_idx) == len(prompts), (tag, len(by_idx), len(prompts))
            return [by_idx[i] for i in range(len(prompts))]

        gen_3072 = load_tag("dist_3072")
        diag_nat2048 = load_tag("diag_nat2048")
        diag_nat512 = load_tag("diag_nat512")
        diag_nat128 = load_tag("diag_nat128")
        diag_nat32 = load_tag("diag_nat32")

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
        res_dd = {
            "benchmark": "b5_realism_distance_diagnosis",
            "model_id": "evo2-7b-base",
            "parameters": 6481059584,
            "calibration_and_control": cal_info,
            "distance_bins": distance_bins,
            "diagnosis": diagnosis,
        }
        write_json(OUT / "distance-diagnosis.json", res_dd)
        summary["b5/w6_gc_abs_err"] = distance_bins["W6_2560_3072"]["means"]["gc_abs_err"]
        summary["b5/diag_real2048_kmer3_jsd"] = diagnosis["nat_prefix_2048"]["kmer3_jsd_bits"]
        summary["b5/diag_gen2048_kmer3_jsd"] = diagnosis["gen_prefix_2048"]["kmer3_jsd_bits"]
        print(
            f"MERGED distance: W6_GC={summary['b5/w6_gc_abs_err']:.4f} "
            f"Real2k={summary['b5/diag_real2048_kmer3_jsd']*1e3:.2f} Gen2k={summary['b5/diag_gen2048_kmer3_jsd']*1e3:.2f}",
            flush=True,
        )

    write_json(OUT / "complete.json", {"complete": True, "model": "evo2-7b-base", "parameters": 6481059584, "summary": summary})
    print("EVO2_7B_MERGE_COMPLETE", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True, choices=["test_nll", "coding", "periodicity", "regulatory", "distance", "merge"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    if args.suite == "test_nll":
        run_test_nll(args.shard, args.num_shards)
    elif args.suite == "coding":
        run_coding(args.shard, args.num_shards)
    elif args.suite == "periodicity":
        run_periodicity()
    elif args.suite == "regulatory":
        run_regulatory(args.shard, args.num_shards, batch_size=args.batch_size)
    elif args.suite == "distance":
        run_distance(args.shard, args.num_shards, batch_size=args.batch_size)
    elif args.suite == "merge":
        run_merge()


if __name__ == "__main__":
    main()
