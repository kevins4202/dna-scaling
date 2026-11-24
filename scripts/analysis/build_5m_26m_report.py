"""Build all figures and compiled data JSON for the 5M-26M pure-cosine + pre-muP 24L project report."""
import csv
import glob
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/project-summary-5m-26m-v1"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

WIDTH_COLORS = {
    224: "#1b9e77",
    320: "#7570b3",
    384: "#e7298a",
    448: "#d95f02",
    512: "#1f4e8c",
}
WIDTH_LABELS = {
    224: "w224 (5.2M)",
    320: "w320 (10.4M)",
    384: "w384 (14.9M)",
    448: "w448 (20.1M)",
    512: "w512 (26.1M)",
}


def load_all():
    # 1. 5x5 grid endpoints
    grid = []
    with (ROOT / "reports/gtdb-official-mup-grid-fit-v1/grid-endpoints.csv").open() as f:
        for row in csv.DictReader(f):
            grid.append({
                "cell": row["cell"],
                "width": int(row["width"]),
                "parameters": int(row["parameters"]),
                "nominal_targets": int(row["nominal_targets"]),
                "actual_targets": int(row["actual_targets"]),
                "steps": int(row["steps"]),
                "fit_partition": row["fit_partition"],
                "reused": row["reused"] == "True",
                "validation_nll": float(row["validation_nll"]),
                "accuracy": float(row["accuracy"]),
            })

    # 2B pure-cosine anchors (w224, w512)
    anchors_2b = {}
    for w, params in [(224, 5223358), (512, 26094880)]:
        comp = json.loads((ROOT / f"reports/gtdb-official-mup-ext-v1/w{w}/w{w}-d2000m/complete.json").read_text())
        ev = json.loads((ROOT / f"reports/gtdb-official-mup-ext-v1/w{w}/w{w}-d2000m/eval-step61035-validation.json").read_text())["evaluation"]
        anchors_2b[w] = {
            "cell": f"w{w}-d2000m",
            "width": w,
            "parameters": params,
            "nominal_targets": 2_000_000_000,
            "actual_targets": int(comp["processed_tokens"]),
            "steps": int(comp["steps"]),
            "validation_nll": float(comp["final_validation_nll"]),
            "accuracy": float(ev["accuracy"]),
        }

    # 2. Chinchilla fit summary
    fit_summary = json.loads((ROOT / "reports/gtdb-official-mup-grid-fit-v1/summary.json").read_text())

    # 3. 1B learning curves (quick-val) for w224..w512
    curves_1b = {}
    for w in [224, 320, 384, 448, 512]:
        pts = []
        for p in glob.glob(str(ROOT / f"reports/gtdb-official-mup-grid-v1/w{w}/w{w}-d1000m/eval-step*-validation-quick.json")):
            d = json.loads(Path(p).read_text())
            if d["step"] > 0:
                pts.append((d["processed_tokens"] / 1e6, d["evaluation"]["ordinary_nll"]))
        curves_1b[w] = sorted(pts)

    # 4. Regulatory benchmarks (full clean_2b)
    reg_summary = json.loads((ROOT / "reports/regulatory-bench-full-v1/summary.json").read_text())
    reg_by_ds = {m["dataset"]: m for m in reg_summary["metrics"] if m["subset"] == "clean_2b"}

    # 5. Bio-bench-suite-v1 (5M-26M @ 1B)
    bio_summary = json.loads((ROOT / "reports/bio-bench-suite-v1/summary.json").read_text())
    bio_5m_26m = {m["model_id"]: m for m in bio_summary["models"] if m["width"] <= 512}
    nat_ref = bio_summary["natural_reference"]

    # 6. Pre-muP 24L models + depth-24l-bench-v1
    screened = [json.loads(l) for l in (ROOT / "data/regulatory-bench-full-v1/screened-records.jsonl").read_text().splitlines() if l.strip()]
    clean_reg = [r for r in screened if not r.get("full_exact") and not r.get("full_near90")]
    depth24 = {}
    for mid, val_nll in [("sp24l-100m-d2000m", 1.1896871118057395), ("sp24l-250m-d1250m", 1.2013094772287485)]:
        d = ROOT / "reports/depth-24l-bench-v1" / mid
        comp = json.loads((d / "complete.json").read_text())
        b2 = json.loads((d / "coding-mutations.json").read_text())
        b3 = json.loads((d / "periodicity.json").read_text())
        b4a = json.loads((d / "gtdb-test-nll.json").read_text())
        b4b = json.loads((d / "generation-structure.json").read_text())
        scores = {}
        with (d / "query-scores.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                scores[r["query_id"]] = r["mean_log_likelihood"]
        reg_scores = {}
        for ds in sorted({r["dataset"] for r in clean_reg}):
            sub = [r for r in clean_reg if r["dataset"] == ds]
            xs = [scores[hashlib.sha256(r["sequence"].encode()).hexdigest()] for r in sub]
            ys = [float(r["target"]) for r in sub]
            reg_scores[ds] = float(spearmanr(xs, ys).statistic)
        depth24[mid] = {
            "complete": comp,
            "val_nll": val_nll,
            "b2": b2,
            "b3": b3,
            "b4a": b4a,
            "b4b": b4b,
            "reg": reg_scores,
        }

    # Earlier 24L GTDB reference points (Val NLL only)
    pre_mup_val = {
        "24L-5M-100M": {"layers": 24, "params": 5_413_780, "tokens": 100e6, "val_nll": 1.254445, "lr": "3e-3"},
        "24L-25M-500M": {"layers": 24, "params": 24_886_444, "tokens": 500e6, "val_nll": 1.240271, "lr": "1e-3"},
        "24L-100M-1B-mid": {"layers": 24, "params": 97_352_024, "tokens": 1000e6, "val_nll": 1.21701, "lr": "3e-4 (mid)"},
        "24L-100M-2B": {"layers": 24, "params": 97_352_024, "tokens": 2000e6, "val_nll": 1.189687, "lr": "1e-3"},
        "24L-250M-1.25B": {"layers": 24, "params": 244_334_860, "tokens": 1250e6, "val_nll": 1.201309, "lr": "3e-4 (stop)"},
        "evo2_7b_base": {"layers": 32, "params": 6_500_000_000, "tokens": None, "val_nll": 0.843361, "lr": "pretrained"},
    }

    return grid, anchors_2b, fit_summary, curves_1b, reg_by_ds, bio_5m_26m, nat_ref, depth24, pre_mup_val


def make_fig1(grid, anchors_2b, curves_1b, bio_5m_26m):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=220)

    # Panel A: Full 5x5 + 2B anchor scaling surface
    ax = axes[0]
    for w in [224, 320, 384, 448, 512]:
        pts = sorted([(r["actual_targets"] / 1e6, r["validation_nll"]) for r in grid if r["width"] == w])
        if w in anchors_2b:
            pts.append((anchors_2b[w]["actual_targets"] / 1e6, anchors_2b[w]["validation_nll"]))
        xs, ys = zip(*pts)
        ax.plot(xs, ys, "o-", color=WIDTH_COLORS[w], lw=2.1, ms=5.5, label=WIDTH_LABELS[w])
    ax.axvspan(45, 500, color="#f4efe6", alpha=0.65, zorder=0)
    ax.text(145, 1.2645, "Pre-asymptotic plateau\n(local GC / k-mer regime)", fontsize=8.2, color="#7a5b2e", ha="center", va="top")
    ax.annotate("Breakout!\nw512 vs w224:\n−9.1 m-nats @ 1B\n−16.1 m-nats @ 2B",
                xy=(2000, anchors_2b[512]["validation_nll"]), xytext=(360, 1.2115),
                fontsize=7.9, fontweight="bold", color="#1f4e8c",
                bbox=dict(boxstyle="round,pad=0.3", fc="#eef4fc", ec="#1f4e8c", lw=0.8, alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#1f4e8c", lw=1.2))
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 250, 500, 1000, 2000])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticklabels(["50M", "100M", "250M", "500M", "1B", "2B"])
    ax.set_xlabel("Training Tokens (DNA bases)")
    ax.set_ylabel("GTDB 512-Genome Validation NLL (nats/base)")
    ax.set_title("A. Pure-Cosine 5M–26M Loss Surface (50M → 2B)")
    ax.set_ylim(1.207, 1.267)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel B: 1B learning curves (w224 & w512) vs independent annealed endpoints
    ax = axes[1]
    for w in [224, 512]:
        cpts = [(x, y) for x, y in curves_1b[w] if x >= 45]
        cx, cy = zip(*cpts)
        ax.plot(cx, cy, "-", color=WIDTH_COLORS[w], lw=1.6, alpha=0.75, label=f"{WIDTH_LABELS[w]} 1B curve (quick-val)")
        epts = sorted([(r["actual_targets"] / 1e6, r["validation_nll"]) for r in grid if r["width"] == w])
        ex, ey = zip(*epts)
        ax.plot(ex, ey, "s--", color=WIDTH_COLORS[w], lw=1.8, ms=6.2, mfc="white", mew=1.6, label=f"{WIDTH_LABELS[w]} annealed endpoints")
    ax.annotate("Midpoint penalty:\n+3.0 to +4.8 m-nats\n(un-annealed LR)",
                xy=(500, 1.2414), xytext=(105, 1.230),
                fontsize=8.0, color="#444444",
                bbox=dict(boxstyle="round,pad=0.3", fc="#f8f8f8", ec="#888888", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.1))
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 250, 500, 1000])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticklabels(["50M", "100M", "250M", "500M", "1B"])
    ax.set_xlabel("Training Tokens (DNA bases)")
    ax.set_ylabel("Validation NLL (nats/base)")
    ax.set_title("B. Monotone 1B Curves & Midpoint Penalty")
    ax.set_ylim(1.222, 1.267)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig1_loss_scaling_5m_26m.png")
    plt.close(fig)


def make_fig2(grid, fit_summary):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.1), dpi=220)

    # Panel A: Observed vs Chinchilla fit20 predictions across all 25 cells (highlighting 5 holdouts)
    ax = axes[0]
    p = fit_summary["fit20_preregistered"]["params"]
    E, A, B, alpha, beta = p["E"], p["A_per_M"], p["B_per_M"], p["alpha"], p["beta"]
    obs_fit, pred_fit, obs_ho, pred_ho, ho_names = [], [], [], [], []
    for r in grid:
        N_m = r["parameters"] / 1e6
        D_m = r["actual_targets"] / 1e6
        pred = E + A * (N_m ** (-alpha)) + B * (D_m ** (-beta))
        if r["fit_partition"] == "prediction_holdout":
            obs_ho.append(r["validation_nll"])
            pred_ho.append(pred)
            ho_names.append(r["cell"])
        else:
            obs_fit.append(r["validation_nll"])
            pred_fit.append(pred)
    lo, hi = 1.222, 1.266
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, alpha=0.6, label="Perfect prediction")
    ax.scatter(obs_fit, pred_fit, s=42, color="#1f4e8c", alpha=0.8, label="20 fit cells (RMSE 1.49 m-nats)")
    ax.scatter(obs_ho, pred_ho, s=75, marker="D", color="#d95f02", edgecolor="black", lw=0.7, zorder=5,
               label="5 holdout cells (RMSE 1.07 m-nats, $R^2$=0.9925)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed Validation NLL (nats/base)")
    ax.set_ylabel("Chinchilla Predicted NLL (nats/base)")
    ax.set_title("A. Tight In-Box Fit (5×5 Grid, 20-Fit / 5-Holdout)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel B: Profile RMSE over irreducible floor E -> flat ridge!
    ax = axes[1]
    prof = fit_summary["profiles"]["E"]
    es = [x["fixed_value"] for x in prof]
    rmses = [x["rmse_nats"] * 1000.0 for x in prof]  # milli-nats
    betas = [x["beta"] for x in prof]
    ax.plot(es, rmses, "o-", color="#1f4e8c", lw=2.2, ms=5.5, label="25-cell RMSE (m-nats)")
    ax.axvline(0.8434, color="#b2182b", ls="--", lw=1.4, label="Evo2-7B Val NLL (0.8434)")
    ax.set_xlabel("Fixed Irreducible Loss Floor $E$ (nats)")
    ax.set_ylabel("25-Cell Fit RMSE (milli-nats)", color="#1f4e8c")
    ax.set_ylim(1.25, 1.60)
    ax.set_title("B. Flat Ridge Over $E$: Exponents Are Unidentifiable")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(es, betas, "s--", color="#d95f02", lw=1.6, ms=4.5, alpha=0.85, label="Fitted data exponent $\\beta$")
    ax2.set_ylabel("Fitted $\\beta$", color="#d95f02")
    ax.text(0.42, 1.54, "RMSE varies < 0.06 m-nats\nacross E ∈ [0.0001, 0.84]!\nJacobian cond = 1.78×10⁸",
            fontsize=8.1, bbox=dict(boxstyle="round,pad=0.35", fc="#fff8ec", ec="#c4781e", alpha=0.95), ha="center")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig2_chinchilla_identifiability.png")
    plt.close(fig)


def make_fig3(reg_by_ds):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=220)

    # Panel A: Kosuri protein expression — data trajectory (w224, w512) + 1B size sweep (5M-26M)
    ax = axes[0]
    kos = reg_by_ds["kosuri_protein"]
    gc_kos = kos["GC_spearman"]
    # Plot w224 and w512 across tokens
    w224_pts = [(100, "w224-d100m"), (1000, "w224-d1000m"), (2000, "w224-d2000m")]
    w512_pts = [(100, "w512-d100m"), (500, "w512-d500m"), (1000, "w512-d1000m"), (2000, "w512-d2000m")]
    for pts, w, lbl in [(w224_pts, 224, "w224 (5.2M)"), (w512_pts, 512, "w512 (26.1M)")]:
        xs = [x for x, _ in pts]
        ys = [kos["spearman"][m] for _, m in pts]
        lo = [kos["spearman"][m] - kos["ci95"][m][0] for _, m in pts]
        hi = [kos["ci95"][m][1] - kos["spearman"][m] for _, m in pts]
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", color=WIDTH_COLORS[w], lw=2.2, ms=6, capsize=3, label=lbl)
    # Plot intermediate 1B sizes at x=1000 with slight horizontal jitter for readability
    for w, jitter in [(320, 0.90), (384, 0.96), (448, 1.05)]:
        m = f"w{w}-d1000m"
        y = kos["spearman"][m]
        ax.scatter([1000 * jitter], [y], s=68, marker="D", color=WIDTH_COLORS[w], edgecolor="black", lw=0.6, zorder=5,
                   label=f"{WIDTH_LABELS[w]} @ 1B")
    ax.text(105, 0.665, f"Trivial GC% baseline: ρ = {gc_kos:+.3f}\n(wrong sign — models beat it by +1.10!)",
            fontsize=7.8, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.32", fc="#fff8ec", ec="#c4781e", alpha=0.95))
    ax.axvspan(500, 1000, color="#eaf3ff", alpha=0.65, zorder=0)
    ax.text(705, 0.665, "500M→1B\nbreakout", fontsize=8.0, color="#1f4e8c", ha="center", va="top", fontweight="bold")
    ax.set_xscale("log")
    ax.set_xticks([100, 500, 1000, 2000])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticklabels(["100M", "500M", "1B", "2B"])
    ax.set_xlabel("Training Tokens (DNA bases)")
    ax.set_ylabel("Spearman $\\rho$ (Higher = Better)")
    ax.set_title("A. Kosuri Protein Expression (Promoter + RBS, n=11,696)")
    ax.set_ylim(0.30, 0.70)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6, ncol=2)

    # Panel B: All 4 promoter-only MPRA datasets on w512 (100M -> 2B)
    ax = axes[1]
    ds_cfg = [
        ("lafleur3a", "LaFleur 3A (n=5,391)", "#1f4e8c", "o-"),
        ("urtecho3c", "Urtecho 3C (n=10,898)", "#d95f02", "s-"),
        ("hossain3d", "Hossain 3D (n=4,350)", "#7570b3", "^-"),
        ("yuS3", "Yu S3 (n=1,493)", "#1b9e77", "D-"),
    ]
    xs = [100, 500, 1000, 2000]
    mids = ["w512-d100m", "w512-d500m", "w512-d1000m", "w512-d2000m"]
    for ds, lbl, col, fmt in ds_cfg:
        ys = [reg_by_ds[ds]["spearman"][m] for m in mids]
        ax.plot(xs, ys, fmt, color=col, lw=2.0, ms=5.8, label=lbl)
    ax.axhline(0.0, color="black", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xticks([100, 500, 1000, 2000])
    ax.set_xticklabels(["100M", "500M", "1B", "2B"])
    ax.set_xlabel("Training Tokens for w512 (26.1M)")
    ax.set_ylabel("Spearman $\\rho$ (Log-Likelihood vs. Promoter Strength)")
    ax.set_title("B. Standalone Synthetic Promoters Become Anti-Correlated")
    ax.set_ylim(-0.65, 0.48)
    ax.text(650, 0.25, "Strong synthetic promoters are\nAT-rich outliers vs. coding-dense\nbacterial genomes → lower log-prob",
            fontsize=8.0, bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#888888", alpha=0.92), ha="center")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig3_regulatory_benchmarks_5m_26m.png")
    plt.close(fig)


def make_fig4(bio_5m_26m, nat_ref):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), dpi=220)
    widths = [224, 320, 384, 448, 512]
    mids = [f"w{w}-d1000m" for w in widths]
    params_m = [bio_5m_26m[m]["parameters"] / 1e6 for m in mids]

    # Panel A: Codon Pos 1 / 2 / 3 NLL + Test NLL across 5M -> 26M @ 1B
    ax = axes[0, 0]
    p1 = [bio_5m_26m[m]["b2"]["annotated_orf_codon_nll"]["pos1_nll"] for m in mids]
    p2 = [bio_5m_26m[m]["b2"]["annotated_orf_codon_nll"]["pos2_nll"] for m in mids]
    p3 = [bio_5m_26m[m]["b2"]["annotated_orf_codon_nll"]["pos3_wobble_nll"] for m in mids]
    tn = [bio_5m_26m[m]["summary"]["b4a/gtdb_test_ordinary_nll"] for m in mids]
    ax.plot(params_m, p1, "s-", color="#7570b3", lw=2.0, ms=5.5, label="Codon Pos 1 (−10.8 m-nats)")
    ax.plot(params_m, p2, "o-", color="#d95f02", lw=2.4, ms=6.2, label="Codon Pos 2 — AA base (−20.3 m-nats!)")
    ax.plot(params_m, tn, "k--", lw=1.6, marker="^", ms=5.0, label="Overall GTDB Test NLL (−9.2 m-nats)")
    ax.plot(params_m, p3, "D-", color="#1b9e77", lw=2.0, ms=5.5, label="Codon Pos 3 — wobble (−6.8 m-nats)")
    ax.set_xscale("log")
    ax.set_xticks(params_m)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticklabels(["5.2M", "10.4M", "14.9M", "20.1M", "26.1M"])
    ax.set_xlabel("Model Parameters (Fixed 1B Tokens)")
    ax.set_ylabel("Per-Base NLL (nats, Lower = Better)")
    ax.set_title("A. Codon Pos 2 (AA Base) Scales 3× Faster Than Wobble")
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", frameon=True, framealpha=0.93, fontsize=7.6)

    # Panel B: Genetic-code mutation AUROCs (#2)
    ax = axes[0, 1]
    au_stop = [bio_5m_26m[m]["summary"]["b2/auroc_syn3_vs_nonsense"] for m in mids]
    au_fs = [bio_5m_26m[m]["summary"]["b2/auroc_inframe3_vs_fs1_post_orf"] for m in mids]
    au_m12 = [bio_5m_26m[m]["summary"]["b2/auroc_syn3_vs_mis12"] for m in mids]
    au_m3 = [bio_5m_26m[m]["summary"]["b2/auroc_syn3_vs_mis3"] for m in mids]
    ax.plot(params_m, au_fs, "^-", color="#1f4e8c", lw=2.1, ms=6, label="In-frame 3bp vs. 1bp Frameshift (~0.98)")
    ax.plot(params_m, au_stop, "o-", color="#1b9e77", lw=2.1, ms=6, label="Synonymous vs. Premature Stop (~0.97)")
    ax.plot(params_m, au_m12, "s-", color="#d95f02", lw=2.1, ms=6, label="Syn Pos3 vs. Missense Pos1/2 (0.48→0.49)")
    ax.plot(params_m, au_m3, "D-", color="#e7298a", lw=2.1, ms=5.5, label="Syn Pos3 vs. Missense Pos3 (~0.48)")
    ax.axhline(0.5, color="gray", ls="--", lw=1.1, label="Random chance (0.50)")
    ax.set_xscale("log")
    ax.set_xticks(params_m)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticklabels(["5.2M", "10.4M", "14.9M", "20.1M", "26.1M"])
    ax.set_xlabel("Model Parameters (Fixed 1B Tokens)")
    ax.set_ylabel("Zero-Shot AUROC (256 Held-Out ORFs)")
    ax.set_ylim(0.40, 1.04)
    ax.set_title("B. Syntax Saturated (~0.98); AA Semantics < 0.50")
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", frameon=True, framealpha=0.93, fontsize=7.6)

    # Panel C: Lag-1..12 per-base NLL autocorrelation (#3)
    ax = axes[1, 0]
    lags = list(range(1, 13))
    for w in [224, 384, 512]:
        ac = bio_5m_26m[f"w{w}-d1000m"]["b3"]["mean_autocorr"]
        vals = [ac[f"lag_{l}"] for l in lags]
        ax.plot(lags, vals, "o-", color=WIDTH_COLORS[w], lw=2.0, ms=5.2, label=WIDTH_LABELS[w])
    for mult3 in [3, 6, 9, 12]:
        ax.axvline(mult3, color="#c4781e", ls=":", lw=1.0, alpha=0.65)
    ax.set_xticks(lags)
    ax.set_ylim(-0.016, 0.064)
    ax.set_xlabel("Base-Pair Lag $k$ (512 Held-Out Validation Genomes)")
    ax.set_ylabel("Per-Base NLL Autocorrelation $r_k$")
    ax.set_title("C. Strong 3-bp Codon Periodicity (Spikes at Lags 3, 6, 9, 12)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=7.8)

    # Panel D: Free-generation realism ratios vs Natural GTDB reference (#4B)
    ax = axes[1, 1]
    metrics_spec = [
        ("Longest\nORF (bp)", "longest_orf_bp_mean"),
        ("Prompt\nGC r", "gc_corr_with_prompt"),
        ("Frame Stop\nAsymmetry", "frame_stop_asymmetry"),
        ("Zlib\nRatio", "zlib_compression_ratio"),
        ("Valid\nACGT %", "valid_acgt_fraction"),
    ]
    x = np.arange(len(metrics_spec))
    bar_w = 0.22
    for bi, w in enumerate([224, 384, 512]):
        g = bio_5m_26m[f"w{w}-d1000m"]["b4b"]["generated"]
        ratios = [g[k] / nat_ref[k] for _, k in metrics_spec]
        ax.bar(x + (bi - 1) * bar_w, ratios, width=bar_w, color=WIDTH_COLORS[w], alpha=0.88, label=WIDTH_LABELS[w])
    ax.axhline(1.0, color="#1a7f37", ls="--", lw=1.5, label="Natural GTDB Reference (= 1.00)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in metrics_spec])
    ax.set_ylabel("Generated / Natural GTDB Ratio")
    ax.set_ylim(0.75, 1.32)
    ax.set_title("D. Free Generation (64 × 1 kb) vs. Natural GTDB")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.6)

    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    fig.savefig(OUT / "fig4_bio_coding_periodicity_gen_5m_26m.png")
    plt.close(fig)


def make_fig5(grid, anchors_2b, reg_by_ds, bio_5m_26m, depth24, pre_mup_val):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=220)

    # Panel A: Test NLL vs Amino-Acid Semantics AUROC (12L 5M-26M vs 24L 100M & 250M)
    ax = axes[0]
    mids_12 = [f"w{w}-d1000m" for w in [224, 320, 384, 448, 512]]
    tn_12 = [bio_5m_26m[m]["summary"]["b4a/gtdb_test_ordinary_nll"] for m in mids_12]
    m12_12 = [bio_5m_26m[m]["summary"]["b2/auroc_syn3_vs_mis12"] for m in mids_12]
    m3_12 = [bio_5m_26m[m]["summary"]["b2/auroc_syn3_vs_mis3"] for m in mids_12]

    tn_24 = [depth24["sp24l-250m-d1250m"]["b4a"]["ordinary_nll"], depth24["sp24l-100m-d2000m"]["b4a"]["ordinary_nll"]]
    m12_24 = [depth24["sp24l-250m-d1250m"]["b2"]["aurocs"]["syn_pos3_vs_mis_pos12_total_lp"],
              depth24["sp24l-100m-d2000m"]["b2"]["aurocs"]["syn_pos3_vs_mis_pos12_total_lp"]]
    m3_24 = [depth24["sp24l-250m-d1250m"]["b2"]["aurocs"]["syn_pos3_vs_mis_pos3_total_lp"],
             depth24["sp24l-100m-d2000m"]["b2"]["aurocs"]["syn_pos3_vs_mis_pos3_total_lp"]]

    ax.plot(tn_12, m12_12, "o-", color="#1f4e8c", lw=2.0, ms=5.5, label="12L μP (5M–26M @ 1B): Syn3 vs Mis1/2")
    ax.plot(tn_12, m3_12, "s--", color="#4e90c8", lw=1.6, ms=5.0, label="12L μP (5M–26M @ 1B): Syn3 vs Mis3")
    ax.scatter(tn_24, m12_24, s=85, marker="D", color="#d95f02", edgecolor="black", lw=0.7, zorder=5, label="24L SP (100M/250M): Syn3 vs Mis1/2")
    ax.scatter(tn_24, m3_24, s=75, marker="^", color="#b2182b", edgecolor="black", lw=0.7, zorder=5, label="24L SP (100M/250M): Syn3 vs Mis3")
    ax.axhline(0.50, color="black", ls="--", lw=1.1)
    ax.axvline(1.20, color="#c4781e", ls=":", lw=1.3)
    ax.text(1.2015, 0.546, "Emergence\n~1.20 nats", fontsize=7.6, color="#9e5b12", ha="right", va="top", fontweight="bold")
    ax.annotate("24L 100M\n(0.534)", xy=(tn_24[1], m12_24[1]), xytext=(1.186, 0.541),
                fontsize=7.6, fontweight="bold", color="#d95f02", ha="center")
    ax.invert_xaxis()
    ax.set_xlim(1.233, 1.178)
    ax.set_ylim(0.445, 0.556)
    ax.set_xlabel("Untouched GTDB Test NLL (Better →)")
    ax.set_ylabel("Zero-Shot Coding AUROC")
    ax.set_title("A. Crossing 1.20 Nats Unlocks AA Semantics")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.7)

    # Panel B: Head-to-head on identical shared benchmarks
    ax = axes[1]
    cats = ["Kosuri\nExpr. ρ", "Syn3 vs\nStop", "3bp vs\n1bp FS", "Syn3 vs\nMis1/2", "Syn3 vs\nMis3", "Gen\nGC r"]
    v_w512 = [
        reg_by_ds["kosuri_protein"]["spearman"]["w512-d1000m"],
        bio_5m_26m["w512-d1000m"]["summary"]["b2/auroc_syn3_vs_nonsense"],
        bio_5m_26m["w512-d1000m"]["summary"]["b2/auroc_inframe3_vs_fs1_post_orf"],
        bio_5m_26m["w512-d1000m"]["summary"]["b2/auroc_syn3_vs_mis12"],
        bio_5m_26m["w512-d1000m"]["summary"]["b2/auroc_syn3_vs_mis3"],
        bio_5m_26m["w512-d1000m"]["b4b"]["generated"]["gc_corr_with_prompt"],
    ]
    v_24_100 = [
        depth24["sp24l-100m-d2000m"]["reg"]["kosuri_protein"],
        depth24["sp24l-100m-d2000m"]["b2"]["aurocs"]["syn_pos3_vs_nonsense_total_lp"],
        depth24["sp24l-100m-d2000m"]["b2"]["aurocs"]["inframe_3bp_vs_frameshift_1bp_post_orf_mean_lp"],
        depth24["sp24l-100m-d2000m"]["b2"]["aurocs"]["syn_pos3_vs_mis_pos12_total_lp"],
        depth24["sp24l-100m-d2000m"]["b2"]["aurocs"]["syn_pos3_vs_mis_pos3_total_lp"],
        depth24["sp24l-100m-d2000m"]["b4b"]["generated"]["gc_corr_with_prompt"],
    ]
    v_24_250 = [
        depth24["sp24l-250m-d1250m"]["reg"]["kosuri_protein"],
        depth24["sp24l-250m-d1250m"]["b2"]["aurocs"]["syn_pos3_vs_nonsense_total_lp"],
        depth24["sp24l-250m-d1250m"]["b2"]["aurocs"]["inframe_3bp_vs_frameshift_1bp_post_orf_mean_lp"],
        depth24["sp24l-250m-d1250m"]["b2"]["aurocs"]["syn_pos3_vs_mis_pos12_total_lp"],
        depth24["sp24l-250m-d1250m"]["b2"]["aurocs"]["syn_pos3_vs_mis_pos3_total_lp"],
        depth24["sp24l-250m-d1250m"]["b4b"]["generated"]["gc_corr_with_prompt"],
    ]
    x = np.arange(len(cats))
    bw = 0.26
    ax.bar(x - bw, v_w512, bw, color="#1f4e8c", label="12L μP 26M @ 1B")
    ax.bar(x, v_24_250, bw, color="#e68a2e", label="24L SP 244M @ 1.25B")
    ax.bar(x + bw, v_24_100, bw, color="#b2182b", label="24L SP 97M @ 2B")
    ax.axhline(0.50, color="gray", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(0.40, 1.05)
    ax.set_ylabel("Score (Spearman ρ / AUROC / r)")
    ax.set_title("B. Identical Shared Benchmarks Head-to-Head")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel C: Val NLL landscape (12L muP 5M-26M vs Pre-muP 24L models)
    ax = axes[2]
    for w in [224, 512]:
        pts = sorted([(r["actual_targets"] / 1e6, r["validation_nll"]) for r in grid if r["width"] == w])
        pts.append((anchors_2b[w]["actual_targets"] / 1e6, anchors_2b[w]["validation_nll"]))
        xs, ys = zip(*pts)
        ax.plot(xs, ys, "o-", color=WIDTH_COLORS[w], lw=2.0, ms=5.0, label=f"12L μP {WIDTH_LABELS[w]}")
    # Pre-muP 24L points
    p24 = [
        (100, pre_mup_val["24L-5M-100M"]["val_nll"], "24L 5M", "#777777", "^"),
        (500, pre_mup_val["24L-25M-500M"]["val_nll"], "24L 25M", "#8c564b", "s"),
        (1250, pre_mup_val["24L-250M-1.25B"]["val_nll"], "24L 244M", "#e68a2e", "D"),
        (2000, pre_mup_val["24L-100M-2B"]["val_nll"], "24L 97M", "#b2182b", "*"),
    ]
    for tx, ty, lbl, col, mk in p24:
        ax.scatter([tx], [ty], s=95 if mk == "*" else 65, marker=mk, color=col, edgecolor="black", lw=0.6, zorder=5, label=lbl)
    ax.annotate("24L 97M @ 2B:\n1.1897 (−21 m-nats\nvs. 12L 26M)",
                xy=(2000, 1.1897), xytext=(155, 1.213),
                fontsize=7.5, fontweight="bold", color="#b2182b",
                bbox=dict(boxstyle="round,pad=0.28", fc="#fff4f4", ec="#b2182b", lw=0.7, alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.1))
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 250, 500, 1000, 2000])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticklabels(["50M", "100M", "250M", "500M", "1B", "2B"])
    ax.set_xlabel("Training Tokens (DNA bases)")
    ax.set_ylabel("GTDB 512-Genome Val NLL (nats)")
    ax.set_ylim(1.183, 1.267)
    ax.set_title("C. Val NLL: 12L μP Grid vs. Pre-μP 24L Runs")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.8, ncol=2)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT / "fig5_pre_mup_24l_comparison.png")
    plt.close(fig)


def main():
    grid, anchors_2b, fit_summary, curves_1b, reg_by_ds, bio_5m_26m, nat_ref, depth24, pre_mup_val = load_all()
    make_fig1(grid, anchors_2b, curves_1b, bio_5m_26m)
    make_fig2(grid, fit_summary)
    make_fig3(reg_by_ds)
    make_fig4(bio_5m_26m, nat_ref)
    make_fig5(grid, anchors_2b, reg_by_ds, bio_5m_26m, depth24, pre_mup_val)

    # Save compiled verification JSON
    compiled = {
        "grid_5x5": grid,
        "anchors_2b": anchors_2b,
        "reg_gc_baselines": {ds: reg_by_ds[ds]["GC_spearman"] for ds in reg_by_ds},
        "reg_5m_26m": {
            ds: {m: reg_by_ds[ds]["spearman"][m] for m in reg_by_ds[ds]["spearman"] if any(m.startswith(f"w{w}-") for w in [224, 320, 384, 448, 512])}
            for ds in reg_by_ds
        },
        "bio_5m_26m_summary": {m: bio_5m_26m[m]["summary"] for m in bio_5m_26m},
        "bio_5m_26m_codon_nll": {m: bio_5m_26m[m]["b2"]["annotated_orf_codon_nll"] for m in bio_5m_26m},
        "natural_reference": nat_ref,
        "depth24_summary": {
            mid: {
                "val_nll": depth24[mid]["val_nll"],
                "test_nll": depth24[mid]["b4a"]["ordinary_nll"],
                "codon_nll": depth24[mid]["b2"]["annotated_orf_codon_nll"],
                "aurocs": depth24[mid]["b2"]["aurocs"],
                "periodicity": {
                    "p3_ac_excess": depth24[mid]["b3"]["period3_excess_autocorr_mean"],
                    "p3_fft_snr": depth24[mid]["b3"]["period3_fft_snr_mean"],
                },
                "gen": depth24[mid]["b4b"]["generated"],
                "reg": depth24[mid]["reg"],
            }
            for mid in depth24
        },
        "pre_mup_val": pre_mup_val,
    }
    (OUT / "compiled-data.json").write_text(json.dumps(compiled, indent=2) + "\n")
    print("ALL 5 FIGURES & compiled-data.json GENERATED SUCCESSFULLY in", OUT)
    print("GC baselines:", compiled["reg_gc_baselines"])


if __name__ == "__main__":
    main()
