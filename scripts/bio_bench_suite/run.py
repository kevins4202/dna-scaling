"""Frozen single-GPU runner for bio-bench-suite-v1 (Benchmarks #2, #3, #4A Test NLL, #4B Free Generation).

Enforces strict checkpoint SHA-256 verification, strict module reload, forbidden optimizer updates,
8-window GTDB validation replay (<= 1e-6), and immutable parameter digest before & after evaluation.
"""
import collections
import contextlib
import hashlib
import importlib.util
import json
import math
import os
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

spec = importlib.util.spec_from_file_location("reference", ROOT / "scripts/gtdb_250m/run.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

STUDY = "bio-bench-suite-v1"
DATA = ROOT / "data" / STUDY
OUT = ROOT / "reports" / STUDY
sha = ref.sha
read = ref.read
write = ref.write

STOPS = {"TAA", "TAG", "TGA"}
ACGT_SET = set("ACGT")
REV_COMP = str.maketrans("ACGT", "TGCA")


def auroc_pos_greater(pos_vals, neg_vals) -> float:
    """Exact Mann-Whitney AUROC for P(pos > neg) + 0.5 * P(pos == neg)."""
    pos = np.asarray(pos_vals, dtype=np.float64)
    neg = np.asarray(neg_vals, dtype=np.float64)
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def per_base_nll(engine, seq: str) -> np.ndarray:
    """Exact single-sequence per-base NLL under BF16 weights + reference FFT64 + FP32 CE."""
    chars = list(seq.encode("ascii"))
    n = len(chars) - 1
    assert 0 < n <= 4095
    x = torch.ones((1, 4096), device="cuda", dtype=torch.long)
    x[0, : len(chars)] = torch.tensor(chars, device="cuda")
    x[(x >= 97) & (x <= 122)] -= 32
    target = x[0, 1 : n + 1].clone()
    with torch.no_grad(), ref.frozen.reference_fft():
        out = engine((x, torch.arange(4096, device="cuda")[None, :], None))
        z = out if isinstance(out, torch.Tensor) else out[0]
        assert torch.isfinite(z[0, :n]).all()
        nll = F.cross_entropy(z[0, :n].float(), target, reduction="none")
    return nll.double().cpu().numpy()


def run_coding_mutations(engine, dest: Path, mh: str) -> dict:
    """Benchmark #2 (+ annotated codon pos 1/2/3 NLL for #3)."""
    summary_path = dest / "coding-mutations.json"
    scores_path = dest / "coding-scores.jsonl"
    if summary_path.exists():
        saved = read(summary_path)
        if saved.get("manifest_sha256") == mh:
            return saved

    records = ref.rows(DATA / "coding-mutations.jsonl")
    t0 = time.time()

    # Group by orf_id preserving exact order
    by_orf = collections.OrderedDict()
    for r in records:
        by_orf.setdefault(r["orf_id"], []).append(r)

    # Codon-position NLL accumulators across the 256 WT ORFs (strictly interior coding bases)
    codon_pos_sums = [0.0, 0.0, 0.0]
    codon_pos_counts = [0, 0, 0]
    flank_sum = 0.0
    flank_count = 0
    per_orf_wobble = []

    scored_rows = []
    for idx, (orf_id, variants) in enumerate(by_orf.items()):
        wt_rec = next(v for v in variants if v["variant_class"] == "wt")
        wt_nll = per_base_nll(engine, wt_rec["sequence"])
        orf_s = int(wt_rec["orf_start"])
        orf_e = int(wt_rec["orf_end"])

        # Per-base NLL[p] predicts base at index p+1 (so predicting index b uses wt_nll[b-1])
        orf_c_sums = [0.0, 0.0, 0.0]
        orf_c_cnts = [0, 0, 0]
        for b in range(orf_s + 3, orf_e - 3):  # skip start/stop codons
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

        # Flanks (skip first 64 bp warmup at start of window)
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
                "manifest_sha256": mh,
            }
        )

        for v in variants:
            if v["variant_class"] == "wt":
                continue
            m_nll = per_base_nll(engine, v["sequence"])
            m_total_lp = float(-m_nll.sum())
            m_mean_lp = float(-m_nll.mean())
            mpos = int(v["mut_pos"])
            # Post-mutation ORF region: from mpos to end of ORF (adjusted for deletion length)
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
                    "manifest_sha256": mh,
                }
            )

        if (idx + 1) % 32 == 0:
            print(f"CODING_ORFS {idx + 1}/{len(by_orf)} elapsed={time.time() - t0:.1f}s", flush=True)

    scores_path.write_text("\n".join(json.dumps(x, allow_nan=False) for x in scored_rows) + "\n")

    # Aggregate statistics by variant class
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

    # Exact AUROCs (higher delta_logp = more tolerated/benign)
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

    # Paired per-ORF win rates (fraction of 256 genomes where benign class scores higher)
    per_orf_cls = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in scored_rows:
        per_orf_cls[r["orf_id"]][r["variant_class"]].append(r)

    def paired_win_rate(benign_cls, del_cls, field):
        wins = 0
        ties = 0
        total = 0
        for oid, d in per_orf_cls.items():
            b_mean = float(np.mean([x[field] for x in d[benign_cls]]))
            d_mean = float(np.mean([x[field] for x in d[del_cls]]))
            if b_mean > d_mean:
                wins += 1
            elif b_mean == d_mean:
                ties += 1
            total += 1
        return float((wins + 0.5 * ties) / total)

    paired_accuracy = {
        "syn_pos3_gt_mis_pos3": paired_win_rate("syn_pos3", "mis_pos3", "delta_log_likelihood"),
        "syn_pos3_gt_mis_pos12": paired_win_rate("syn_pos3", "mis_pos12", "delta_log_likelihood"),
        "syn_pos3_gt_nonsense": paired_win_rate("syn_pos3", "nonsense", "delta_log_likelihood"),
        "inframe_3bp_gt_frameshift_1bp_mean_lp": paired_win_rate(
            "inframe_3bp_del", "frameshift_1bp", "delta_mean_log_likelihood"
        ),
        "inframe_3bp_gt_frameshift_1bp_post_orf": paired_win_rate(
            "inframe_3bp_del", "frameshift_1bp", "delta_post_mut_mean_logp"
        ),
    }

    pos1_nll = codon_pos_sums[0] / codon_pos_counts[0]
    pos2_nll = codon_pos_sums[1] / codon_pos_counts[1]
    pos3_nll = codon_pos_sums[2] / codon_pos_counts[2]
    wobble_arr = np.array(per_orf_wobble, dtype=np.float64)

    result = {
        "benchmark": "b2_coding_mutations",
        "manifest_sha256": mh,
        "orfs": len(by_orf),
        "total_scored_sequences": len(scored_rows),
        "scores_sha256": sha(scores_path),
        "elapsed_seconds": time.time() - t0,
        "class_stats": class_stats,
        "aurocs": aurocs,
        "paired_genome_win_rates": paired_accuracy,
        "annotated_orf_codon_nll": {
            "pos1_nll": float(pos1_nll),
            "pos2_nll": float(pos2_nll),
            "pos3_wobble_nll": float(pos3_nll),
            "flank_nll": float(flank_sum / max(flank_count, 1)),
            "wobble_excess_pos3_minus_mean12": float(pos3_nll - 0.5 * (pos1_nll + pos2_nll)),
            "per_orf_wobble_excess_mean": float(wobble_arr.mean()),
            "per_orf_wobble_excess_se": float(wobble_arr.std(ddof=1) / math.sqrt(len(wobble_arr))),
            "frac_orfs_wobble_gt_0": float(np.mean(wobble_arr > 0)),
        },
    }
    write(summary_path, result)
    return result


def run_periodicity(engine, dest: Path, mh: str) -> dict:
    """Benchmark #3: unannotated genome-wide 3-bp codon periodicity across 512 held-out genomes."""
    summary_path = dest / "periodicity.json"
    if summary_path.exists():
        saved = read(summary_path)
        if saved.get("manifest_sha256") == mh:
            return saved

    panel = ref.rows(DATA / "periodicity-panel.jsonl")
    t0 = time.time()

    lags = list(range(1, 13))
    ac_matrix = np.zeros((len(panel), len(lags)), dtype=np.float64)
    p3_snr = np.zeros(len(panel), dtype=np.float64)
    p3_excess = np.zeros(len(panel), dtype=np.float64)
    mean_nlls = np.zeros(len(panel), dtype=np.float64)

    # Skip first 128 bases to avoid start-of-context edge transient; keep 3,960 bases (divisible by 3!)
    start_pos = 128
    seg_len = 3960  # exact multiple of 3 -> FFT bin 1320 is EXACT frequency 1/3!
    k_p3 = seg_len // 3
    freqs = np.fft.rfftfreq(seg_len, d=1.0)
    bg_mask = (freqs >= 0.25) & (freqs <= 0.48) & (np.abs(freqs - 1.0 / 3.0) > 0.015)

    for idx, row in enumerate(panel):
        nll = per_base_nll(engine, row["text"])
        mean_nlls[idx] = float(nll.mean())
        seg = nll[start_pos : start_pos + seg_len]
        centered = seg - seg.mean()
        var = float(np.dot(centered, centered))
        if var > 0:
            for li, lag in enumerate(lags):
                ac_matrix[idx, li] = float(np.dot(centered[:-lag], centered[lag:]) / var)
        p3_excess[idx] = ac_matrix[idx, 2] - 0.5 * (ac_matrix[idx, 1] + ac_matrix[idx, 3])

        spec = np.abs(np.fft.rfft(centered)) ** 2
        # Local peak in +-1 bin around exact f=1/3 divided by median background power
        peak_p3 = float(spec[k_p3 - 1 : k_p3 + 2].mean())
        bg_med = float(np.median(spec[bg_mask]))
        p3_snr[idx] = peak_p3 / max(bg_med, 1e-12)

        if (idx + 1) % 128 == 0:
            print(f"PERIODICITY {idx + 1}/{len(panel)} elapsed={time.time() - t0:.1f}s", flush=True)

    mean_ac = {f"lag_{lag}": float(ac_matrix[:, li].mean()) for li, lag in enumerate(lags)}
    se_ac = {
        f"lag_{lag}": float(ac_matrix[:, li].std(ddof=1) / math.sqrt(len(panel)))
        for li, lag in enumerate(lags)
    }

    result = {
        "benchmark": "b3_codon_periodicity",
        "manifest_sha256": mh,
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
    }
    write(summary_path, result)
    return result


def run_gtdb_test_nll(engine, dest: Path, mh: str) -> dict:
    """Benchmark #4A: One-shot untouched GTDB 512-genome Test NLL (4,096 windows)."""
    summary_path = dest / "gtdb-test-nll.json"
    if summary_path.exists():
        saved = read(summary_path)
        if saved.get("manifest_sha256") == mh:
            return saved

    test_panel = ref.rows(ROOT / "data/gtdb-100m-v1/test.jsonl")
    t0 = time.time()
    ev = ref.evaluate(engine, test_panel)
    engine.eval()
    result = {
        "benchmark": "b4a_gtdb_test_nll",
        "manifest_sha256": mh,
        "elapsed_seconds": time.time() - t0,
        "windows": len(test_panel),
        "genomes": int(ev["genomes"]),
        "tokens": int(ev["tokens"]),
        "ordinary_nll": float(ev["ordinary_nll"]),
        "weighted_nll": float(ev["weighted_nll"]),
        "genome_macro_nll": float(ev["genome_macro_nll"]),
        "perplexity": float(ev["perplexity"]),
        "accuracy": float(ev["accuracy"]),
        "domain_nll": {k: float(v) for k, v in ev["domain_nll"].items()},
    }
    write(summary_path, result)
    return result


def kmer_distribution(seqs: list[str], k: int) -> np.ndarray:
    """Normalized ACGT k-mer frequency vector (with tiny smoothing 1e-12 for JSD)."""
    base_to_idx = {"A": 0, "C": 1, "G": 2, "T": 3}
    counts = np.zeros(4 ** k, dtype=np.float64)
    mask = (1 << (2 * k)) - 1
    for s in seqs:
        su = s.upper()
        code = 0
        valid = 0
        for ch in su:
            b = base_to_idx.get(ch)
            if b is None:
                code = 0
                valid = 0
                continue
            code = ((code << 2) | b) & mask
            valid += 1
            if valid >= k:
                counts[code] += 1.0
    total = counts.sum()
    if total <= 0:
        return np.full(4 ** k, 1.0 / (4 ** k), dtype=np.float64)
    p = counts / total
    return p


def jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (0 = identical, 1 = disjoint)."""
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-30))))
    return 0.5 * (kl(p, m) + kl(q, m))


def sequence_bio_metrics(seq: str) -> dict:
    """Biological coding & complexity diagnostics on a 1,024-bp DNA sequence (no CNN)."""
    su = seq.upper()
    n = len(su)
    valid_acgt = sum(1 for c in su if c in ACGT_SET) / max(n, 1)
    clean = "".join(c for c in su if c in ACGT_SET)
    nc = len(clean)
    gc = (clean.count("G") + clean.count("C")) / max(nc, 1)

    # Longest stop-free ORF (and >=300bp ORF coverage) across all 6 reading frames
    rc = clean.translate(REV_COMP)[::-1]
    longest_orf = 0
    covered = np.zeros(nc, dtype=bool)
    frame_stop_rates = []
    for strand_idx, strand in enumerate((clean, rc)):
        for frame in range(3):
            codons = [strand[i : i + 3] for i in range(frame, nc - 2, 3)]
            n_cod = len(codons)
            if n_cod == 0:
                frame_stop_rates.append(0.0)
                continue
            n_stops = sum(1 for c in codons if c in STOPS)
            frame_stop_rates.append(n_stops / n_cod)
            # Stop-free stretches (internal/boundary ORFs across a 1,024-bp window)
            run_start = 0
            for ci, c in enumerate(codons):
                if c in STOPS:
                    run_bp = (ci - run_start) * 3
                    if run_bp > longest_orf:
                        longest_orf = run_bp
                    if run_bp >= 300:
                        s0 = frame + run_start * 3
                        e0 = frame + ci * 3
                        if strand_idx == 0:
                            covered[s0:e0] = True
                        else:
                            covered[nc - e0 : nc - s0] = True
                    run_start = ci + 1
            run_bp = (n_cod - run_start) * 3
            if run_bp > longest_orf:
                longest_orf = run_bp
            if run_bp >= 300:
                s0 = frame + run_start * 3
                e0 = frame + n_cod * 3
                if strand_idx == 0:
                    covered[s0:e0] = True
                else:
                    covered[nc - e0 : nc - s0] = True

    # Frame stop asymmetry on forward strand (and best strand): coding DNA suppresses stops in 1 of 3 frames
    fwd_sorted = sorted(frame_stop_rates[:3])
    rev_sorted = sorted(frame_stop_rates[3:])
    best_asym = max(
        0.5 * (fwd_sorted[1] + fwd_sorted[2]) - fwd_sorted[0],
        0.5 * (rev_sorted[1] + rev_sorted[2]) - rev_sorted[0],
    )

    # Homopolymer runs >= 10 bp
    homo_bases = 0
    i = 0
    while i < nc:
        j = i + 1
        while j < nc and clean[j] == clean[i]:
            j += 1
        if j - i >= 10:
            homo_bases += j - i
        i = j

    # 4-mer Shannon entropy (bits, max 8.0)
    p4 = kmer_distribution([clean], 4)
    p4_nz = p4[p4 > 0]
    kmer4_ent = float(-np.sum(p4_nz * np.log2(p4_nz)))

    # Zlib compression ratio (lower = more repetitive/collapsed; real bacterial DNA ~0.30-0.34)
    zratio = len(zlib.compress(su.encode("ascii"), level=6)) / max(len(su), 1)

    return {
        "valid_acgt_fraction": float(valid_acgt),
        "gc": float(gc),
        "longest_orf_bp": int(longest_orf),
        "orf_ge300_coverage": float(covered.mean()) if nc > 0 else 0.0,
        "frame_stop_asymmetry": float(best_asym),
        "min_frame_stop_rate": float(min(frame_stop_rates)) if frame_stop_rates else 0.0,
        "homopolymer_ge10_rate": float(homo_bases / max(nc, 1)),
        "kmer4_entropy_bits": kmer4_ent,
        "zlib_compression_ratio": float(zratio),
    }


def summarize_bio_set(seqs: list[str], prompts_gc: list[float], ref_p3: np.ndarray, ref_p6: np.ndarray) -> dict:
    per = [sequence_bio_metrics(s) for s in seqs]
    gen_gcs = np.array([m["gc"] for m in per], dtype=np.float64)
    pr_gcs = np.array(prompts_gc, dtype=np.float64)
    gc_corr = float(np.corrcoef(pr_gcs, gen_gcs)[0, 1]) if gen_gcs.std() > 1e-12 else 0.0
    p3 = kmer_distribution(seqs, 3)
    p6 = kmer_distribution(seqs, 6)
    return {
        "n_sequences": len(seqs),
        "valid_acgt_fraction": float(np.mean([m["valid_acgt_fraction"] for m in per])),
        "gc_mean": float(gen_gcs.mean()),
        "gc_abs_error_vs_prompt": float(np.mean(np.abs(gen_gcs - pr_gcs))),
        "gc_corr_with_prompt": gc_corr,
        "longest_orf_bp_mean": float(np.mean([m["longest_orf_bp"] for m in per])),
        "longest_orf_bp_median": float(np.median([m["longest_orf_bp"] for m in per])),
        "orf_ge300_coverage": float(np.mean([m["orf_ge300_coverage"] for m in per])),
        "frame_stop_asymmetry": float(np.mean([m["frame_stop_asymmetry"] for m in per])),
        "min_frame_stop_rate": float(np.mean([m["min_frame_stop_rate"] for m in per])),
        "homopolymer_ge10_rate": float(np.mean([m["homopolymer_ge10_rate"] for m in per])),
        "kmer4_entropy_bits": float(np.mean([m["kmer4_entropy_bits"] for m in per])),
        "zlib_compression_ratio": float(np.mean([m["zlib_compression_ratio"] for m in per])),
        "kmer3_jsd_bits": jsd_bits(p3, ref_p3),
        "kmer6_jsd_bits": jsd_bits(p6, ref_p6),
    }


def run_generation_structure(engine, dest: Path, mh: str) -> dict:
    """Benchmark #4B: Free-generation prokaryotic biological structure (64 x 1,024 bp, no CNN)."""
    summary_path = dest / "generation-structure.json"
    gens_path = dest / "generations.jsonl"
    if summary_path.exists():
        saved = read(summary_path)
        if saved.get("manifest_sha256") == mh:
            return saved

    prompts = ref.rows(DATA / "generation-prompts.jsonl")
    t0 = time.time()
    prompt_len = 512
    gen_len = 1024

    # Savanna RowParallelLinear.forward calls .view(-1, D) on Hyena outputs that are
    # non-contiguous when batch_size > 1. Register temporary contiguous pre-hooks for generation.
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

    try:
        # Causality & batch-consistency check (B=2 vs B=1, padding invariance at position prompt_len-1)
        s0 = prompts[0]["prompt_512"]
        s1 = prompts[1]["prompt_512"]
        x1 = torch.ones((1, 4096), device="cuda", dtype=torch.long)
        x1[0, :prompt_len] = torch.tensor(list(s0.encode("ascii")), device="cuda")
        x1_alt = x1.clone()
        x1_alt[0, prompt_len:] = 65  # 'A' in future positions must NOT affect logit at prompt_len-1
        xb = torch.ones((2, 4096), device="cuda", dtype=torch.long)
        xb[0, :prompt_len] = torch.tensor(list(s0.encode("ascii")), device="cuda")
        xb[1, :prompt_len] = torch.tensor(list(s1.encode("ascii")), device="cuda")
        pos1 = torch.arange(4096, device="cuda")[None, :]
        pos2 = pos1.expand(2, 4096).contiguous()
        with torch.no_grad():
            o1 = engine((x1, pos1, None))
            z1 = (o1 if isinstance(o1, torch.Tensor) else o1[0])[0, prompt_len - 1].float()
            o1a = engine((x1_alt, pos1, None))
            z1a = (o1a if isinstance(o1a, torch.Tensor) else o1a[0])[0, prompt_len - 1].float()
            ob = engine((xb, pos2, None))
            zb = (ob if isinstance(ob, torch.Tensor) else ob[0])[0, prompt_len - 1].float()
        # Check causality & batch consistency on probabilities (robust to 1-ULP=0.125 BF16 rounding on dead -20 logits)
        p1 = F.softmax(z1, dim=-1)
        p1a = F.softmax(z1a, dim=-1)
        pb = F.softmax(zb, dim=-1)
        causal_diff = float((p1 - p1a).abs().max().item())
        batch_diff = float((p1 - pb).abs().max().item())
        assert causal_diff < 1e-2, f"Causality prob check failed: {causal_diff}"
        assert batch_diff < 1e-2, f"Batch prob consistency check failed: {batch_diff}"

        # Try B=32 first (2 batches for 64 prompts), fallback to B=16 if OOM
        batch_size = 32
        generated_texts = []
        start_idx = 0
        while start_idx < len(prompts):
            cur_bs = min(batch_size, len(prompts) - start_idx)
            batch_items = prompts[start_idx : start_idx + cur_bs]
            try:
                buf = torch.ones((cur_bs, 4096), device="cuda", dtype=torch.long)
                for j, item in enumerate(batch_items):
                    buf[j, :prompt_len] = torch.tensor(list(item["prompt_512"].encode("ascii")), device="cuda")
                pos_ids = torch.arange(4096, device="cuda")[None, :].expand(cur_bs, 4096).contiguous()
                gens = [torch.Generator(device="cuda").manual_seed(6200 + int(it["prompt_idx"])) for it in batch_items]

                with torch.no_grad():
                    for step in range(gen_len):
                        cur_pos = prompt_len + step
                        out = engine((buf, pos_ids, None))
                        z = out if isinstance(out, torch.Tensor) else out[0]
                        logits = z[:, cur_pos - 1, :].float()
                        probs = F.softmax(logits, dim=-1)
                        next_toks = torch.empty(cur_bs, device="cuda", dtype=torch.long)
                        for j in range(cur_bs):
                            next_toks[j] = torch.multinomial(probs[j], num_samples=1, generator=gens[j])[0]
                        buf[:, cur_pos] = next_toks
                        if (step + 1) % 256 == 0:
                            print(
                                f"GEN batch={start_idx}..{start_idx+cur_bs-1} step={step+1}/{gen_len} elapsed={time.time()-t0:.1f}s",
                                flush=True,
                            )

                for j, item in enumerate(batch_items):
                    toks = buf[j, prompt_len : prompt_len + gen_len].cpu().tolist()
                    # Decode ASCII bytes cleanly (non-printable bytes mapped to 'N')
                    text = "".join(chr(t) if 32 <= t < 127 else "N" for t in toks)
                    generated_texts.append((item, text))
                start_idx += cur_bs
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and batch_size > 8:
                    torch.cuda.empty_cache()
                    batch_size //= 2
                    print(f"OOM at bs={cur_bs}, retrying with batch_size={batch_size}", flush=True)
                else:
                    raise
    finally:
        for h in hooks:
            h.remove()

    assert len(generated_texts) == len(prompts)
    gen_records = []
    for item, gtext in generated_texts:
        gen_records.append(
            {
                "prompt_idx": item["prompt_idx"],
                "assembly": item["assembly"],
                "gc_quartile": item["gc_quartile"],
                "prompt_gc": item["prompt_gc"],
                "natural_gc": item["natural_gc"],
                "generated_continuation_1024": gtext,
                "metrics": sequence_bio_metrics(gtext),
                "manifest_sha256": mh,
            }
        )
    gens_path.write_text("\n".join(json.dumps(x, allow_nan=False) for x in gen_records) + "\n")

    nat_seqs = [p["natural_continuation_1024"] for p in prompts]
    gen_seqs = [g for _, g in generated_texts]
    pr_gcs = [p["prompt_gc"] for p in prompts]
    ref_p3 = kmer_distribution(nat_seqs, 3)
    ref_p6 = kmer_distribution(nat_seqs, 6)

    result = {
        "benchmark": "b4b_generation_structure",
        "manifest_sha256": mh,
        "elapsed_seconds": time.time() - t0,
        "batch_size_used": batch_size,
        "prompt_len": prompt_len,
        "continuation_len": gen_len,
        "temperature": 1.0,
        "causal_check_max_abs_diff": causal_diff,
        "batch_check_max_abs_diff": batch_diff,
        "generations_sha256": sha(gens_path),
        "generated": summarize_bio_set(gen_seqs, pr_gcs, ref_p3, ref_p6),
        "natural_reference": summarize_bio_set(nat_seqs, pr_gcs, ref_p3, ref_p6),
    }
    write(summary_path, result)
    return result


def main() -> None:
    manifest = read(OUT / "models.json")
    mh = sha(OUT / "models.json")
    data_manifest = read(DATA / "manifest.json")
    for fname, expected_h in data_manifest["files_sha256"].items():
        assert sha(DATA / fname) == expected_h, fname
    assert sha(ROOT / "data/gtdb-100m-v1/validation.jsonl") == data_manifest["source_validation_sha256"]
    assert sha(ROOT / "data/gtdb-100m-v1/test.jsonl") == data_manifest["source_test_sha256"]

    model_id = os.environ["BIO_MODEL_ID"]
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
            "data_manifest_sha256": sha(DATA / "manifest.json"),
            "parameter_digest": before,
            "model_state_hashes": model_state_hashes,
        },
    )

    runid = hashlib.sha256((STUDY + "/" + model_id + "/" + mh).encode()).hexdigest()[:16]
    run = wandb.init(
        entity="ksong_",
        project="dna-scaling",
        id=runid,
        name=f"bio-suite-{model_id}",
        group=STUDY,
        job_type="frozen-bio-suite",
        resume="allow",
        config={
            "manifest_sha256": mh,
            "model_id": model_id,
            "width": width,
            "parameters": item["parameters"],
            "schedule": item["schedule"],
            "training_targets": item["actual_targets"],
            "checkpoint_step": step,
            "slices": item["slices"],
            "no_finetuning": True,
        },
        settings=wandb.Settings(disable_code=True, disable_git=True, console="off"),
    )
    write(dest / "wandb.json", {"url": run.url, "id": run.id, "manifest_sha256": mh})

    t_all = time.time()
    print(f"START {model_id} b2_coding_mutations", flush=True)
    b2 = run_coding_mutations(engine, dest, mh)
    print(f"START {model_id} b3_codon_periodicity", flush=True)
    b3 = run_periodicity(engine, dest, mh)
    print(f"START {model_id} b4a_gtdb_test_nll", flush=True)
    b4a = run_gtdb_test_nll(engine, dest, mh)
    print(f"START {model_id} b4b_generation_structure", flush=True)
    b4b = run_generation_structure(engine, dest, mh)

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
    run.log(summary_metrics)
    run.summary.update(summary_metrics)
    run.summary["suite_complete"] = True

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
            "slices": item["slices"],
            "strict_reload": True,
            "validation_replay_max_difference": diff,
            "parameters_unchanged": before == after,
            "native_checkpoint_files_unchanged": True,
            "manifest_sha256": mh,
            "data_manifest_sha256": sha(DATA / "manifest.json"),
            "elapsed_seconds": time.time() - t_all,
            "summary": summary_metrics,
        },
    )
    run.finish()
    torch.distributed.destroy_process_group()
    print(f"COMPLETE {model_id} elapsed={time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
