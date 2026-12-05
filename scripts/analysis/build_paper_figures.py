"""Generate 6 bare-bones 250-DPI paper-only figures into poster_and_paper/figures/paper_additions/.

Covers:
  01_completep_lr_transfer_p1_p2.png   : Phase 1 + Phase 2a CompleteP width/depth LR transfer vs 12L SP
  02_completep_vs_mup_sp_2b.png        : Matched 5M->100M @ 2B Val NLL (12L/24L Vanilla muP vs CompleteP vs 24L SP)
  03_completep_broken_law_extrap.png   : CompleteP 30-cell fit (5M-26M) -> held-out 58M & 103M extrapolation
  04_depth_tradeoff_12l_vs_24l_completep.png : 2x2 12L vs 24L CompleteP (Test NLL, Kosuri, W6 GC, Gen2048 JSD)
  05_posttrain_bon_scaling.png         : Sequence Best-of-N (N=1..8, R_full vs R_gc_only) + Chunk Best-of-4
  06_posttrain_method_comparison.png   : 2x2 CIS 6200 Topic 5 head-to-head across 4 individual structural metrics
"""
from __future__ import annotations
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
ARCH = REP / "archive"
OUT = ROOT / "poster_and_paper/figures/paper_additions"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": False,
    "legend.fontsize": 8.4,
    "figure.dpi": 250,
})


def read_json(p: pathlib.Path) -> dict:
    return json.loads(p.read_text())


def read_val_nll(comp_path: pathlib.Path) -> float:
    d = read_json(comp_path)
    v = d.get("final_validation_ordinary_nll")
    if v is None:
        v = d.get("final_validation_nll")
        v = v["ordinary_nll"] if isinstance(v, dict) else v
    return float(v)


def fig01_lr_transfer():
    p1_lrs = [1e-3, 2e-3, 3e-3, 5e-3, 8e-3]
    p1_vals = [
        read_val_nll(REP / f"gtdb-completep-p1-lr-v1/L12-w224/L12-w224-lr{s}/complete.json")
        for s in ["1e-3", "2e-3", "3e-3", "5e-3", "8e-3"]
    ]
    p2_lrs = [2e-3, 3e-3, 5e-3, 8e-3]
    p2_12 = [
        read_val_nll(REP / f"gtdb-completep-p2-xfer-v1/L12-w512/L12-w512-lr{s}/complete.json")
        for s in ["2e-3", "3e-3", "5e-3", "8e-3"]
    ]
    p2_24 = [
        read_val_nll(REP / f"gtdb-completep-p2-xfer-v1/L24-w352/L24-w352-lr{s}/complete.json")
        for s in ["2e-3", "3e-3", "5e-3", "8e-3"]
    ]
    sp_lrs = [1e-3, 2e-3, 3e-3, 5e-3]
    sp_12 = [
        read_val_nll(REP / f"gtdb-12l-sp-w512-v1/L12-w512-sp-lr{s}/complete.json")
        for s in ["1e-3", "2e-3", "3e-3", "5e-3"]
    ]

    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    ax.plot(p1_lrs, p1_vals, "-o", color="#1f77b4", lw=2.1, ms=6, label="12L 5.2M CompleteP (base)")
    ax.plot(p2_lrs, p2_12, "-s", color="#2ca02c", lw=2.1, ms=6, label="12L 26.1M CompleteP (5× width)")
    ax.plot(p2_lrs, p2_24, "-^", color="#d62728", lw=2.1, ms=6.2, label="24L 24.9M CompleteP (2× depth)")
    ax.plot(sp_lrs, sp_12, "--D", color="#555555", lw=1.7, ms=5.5, label="12L 26.1M SP (no transfer)")
    ax.axvline(5e-3, color="#888888", linestyle=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_xticks([1e-3, 2e-3, 3e-3, 5e-3, 8e-3])
    ax.set_xticklabels(["1e-3", "2e-3", "3e-3", "5e-3", "8e-3"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Base Learning Rate")
    ax.set_ylabel("GTDB Validation Loss (NLL @ 250M)")
    ax.set_title("CompleteP Width + Depth LR Transfer vs. SP (250M)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "01_completep_lr_transfer_p1_p2.png", bbox_inches="tight")
    plt.close(fig)


def fig02_completep_vs_mup_sp_2b():
    audit = read_json(REP / "completep-scaling-audit-v1/summary.json")
    cp12 = sorted([r for r in audit["train30_cells"] + audit["heldout_12l_2b"] if r["budget_m"] == 2000], key=lambda r: r["params"])
    cp24 = sorted(audit["heldout_24l_2b"], key=lambda r: r["params"])

    # Old 12L vanilla muP @ 2B
    w12_params = {224: 5_223_358, 320: 10_406_656, 384: 14_828_288, 448: 20_079_232, 512: 26_094_880, 768: 57_847_296, 1024: 102_521_408}
    old12 = []
    for src in [ARCH / "gtdb-official-mup-ext-v1", ARCH / "gtdb-official-mup-cos-v1", ARCH / "gtdb-official-mup-2b-mid-v1"]:
        for cf in sorted(src.rglob("complete.json")):
            name = cf.parent.name
            if "wsd" in name.lower() or not name.endswith("d2000m"):
                continue
            w = int(name.split("-")[0][1:])
            evs = sorted(cf.parent.glob("eval-step*-validation.json"), key=lambda p: int(p.name.split("step")[1].split("-")[0]))
            val = float(read_json(evs[-1])["evaluation"]["ordinary_nll"]) if evs else read_val_nll(cf)
            old12.append((w12_params[w], val))
    old12.sort()

    # Old 24L vanilla muP @ 2B
    w24_params = {160: 5_413_780, 224: 10_331_804, 256: 13_380_640, 320: 20_657_960, 352: 24_886_444, 544: 58_514_884, 704: 97_352_024}
    old24 = []
    for w, params in sorted(w24_params.items()):
        cdir = ARCH / f"gtdb-24l-mup-2b-v1/w{w}/w{w}-d2000m"
        evs = sorted(cdir.glob("eval-step*-validation.json"), key=lambda p: int(p.name.split("step")[1].split("-")[0]))
        val = float(read_json(evs[-1])["evaluation"]["ordinary_nll"])
        old24.append((params, val))

    sp24_val = float(read_json(ARCH / "gtdb-100m-v1/100m-lr1e-3/eval-step61035-validation.json")["evaluation"]["ordinary_nll"])

    fig, ax = plt.subplots(figsize=(6.3, 4.4))
    ax.plot([p / 1e6 for p, _ in old24], [v for _, v in old24], "--s", color="#d62728", alpha=0.65, lw=1.7, ms=5.2, label="24L Vanilla μP (5e-3)")
    ax.plot([p / 1e6 for p, _ in old12], [v for _, v in old12], "--o", color="#1f77b4", alpha=0.65, lw=1.7, ms=5.2, label="12L Vanilla μP (3e-3)")
    ax.plot([r["params"] / 1e6 for r in cp24], [r["val_nll"] for r in cp24], "-^", color="#d62728", lw=2.2, ms=6.5, label="24L CompleteP + Bucket-1 (5e-3)")
    ax.plot([r["params"] / 1e6 for r in cp12], [r["val_nll"] for r in cp12], "-o", color="#1f77b4", lw=2.2, ms=6.2, label="12L CompleteP + Bucket-1 (5e-3)")
    ax.scatter([97.35], [sp24_val], marker="*", s=165, color="#111111", zorder=7, label="24L SP Tuned (lr=1e-3)")
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 50, 100])
    ax.set_xticklabels(["5M", "10M", "20M", "50M", "100M"])
    ax.set_xlabel("Model Parameters (2B Tokens)")
    ax.set_ylabel("GTDB Validation Loss (NLL)")
    ax.set_title("Parameterization Scaling at 2B Tokens: 12L & 24L")
    ax.legend(loc="lower left", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(OUT / "02_completep_vs_mup_sp_2b.png", bbox_inches="tight")
    plt.close(fig)


def fig03_completep_broken_law():
    audit = read_json(REP / "completep-scaling-audit-v1/summary.json")
    ch = audit["chinchilla_5p"]
    br = audit["broken_power_law_5p"]

    fig, ax = plt.subplots(figsize=(5.7, 4.3))
    lo, hi = 1.186, 1.268
    ax.plot([lo, hi], [lo, hi], "--", color="black", lw=1.3, label="Perfect prediction")
    ax.scatter(ch["train30"]["obs"], ch["train30"]["preds"], s=30, marker="s", color="#b0b0b0", alpha=0.55, edgecolor="none", label="Chinchilla fit (5M–26M)")
    ax.scatter(br["train30"]["obs"], br["train30"]["preds"], s=32, marker="o", color="#8ab8e6", alpha=0.65, edgecolor="none", label="Broken Power Law fit (5M–26M)")
    ax.scatter(ch["heldout_12l_2b"]["obs"], ch["heldout_12l_2b"]["preds"], s=76, marker="s", color="#555555", edgecolor="black", lw=0.8, zorder=5, label="Chinchilla held-out (58M, 103M)")
    ax.scatter(br["heldout_12l_2b"]["obs"], br["heldout_12l_2b"]["preds"], s=80, marker="o", color="#1f77b4", edgecolor="black", lw=0.8, zorder=6, label="Broken Power Law held-out (58M, 103M)")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed GTDB Validation Loss (NLL)")
    ax.set_ylabel("Predicted GTDB Validation Loss (NLL)")
    ax.set_title("CompleteP Extrapolation: Fit 5M–26M → Test 58M–103M")
    ax.legend(loc="upper left", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(OUT / "03_completep_broken_law_extrap.png", bbox_inches="tight")
    plt.close(fig)


def fig04_depth_tradeoff():
    def load_bench(study, widths, layers):
        reg = read_json(REP / study / "regulatory-summary.json")
        out = []
        for w in widths:
            mid = f"L{layers}-w{w}-d2000m"
            c = read_json(REP / study / mid / "complete.json")
            s = c["summary"]
            out.append({
                "params": c["parameters"] / 1e6,
                "test_nll": s["b4a/gtdb_test_ordinary_nll"],
                "kosuri": reg[mid]["kosuri_protein"]["spearman_rho"],
                "w6_gc": s["b5/w6_gc_abs_err"],
                "gen2048_jsd": s["b5/diag_gen2048_kmer3_jsd"] * 1e3,
            })
        return sorted(out, key=lambda r: r["params"])

    b12 = load_bench("bench-completep-12l-2b-v1", [224, 320, 384, 448, 512, 768, 1024], 12)
    b24 = load_bench("bench-completep-24l-2b-v1", [160, 256, 352, 544, 704], 24)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    panels = [
        ("test_nll", "GTDB Test Loss (NLL ↓)", "Test Loss: 12L Wins"),
        ("kosuri", "Kosuri Expression (Spearman ρ ↑)", "Regulatory Scoring: Comparable"),
        ("w6_gc", "W6 (2.5–3.0 kb) GC Drift ↓", "3.0 kb GC Drift: 24L Wins"),
        ("gen2048_jsd", "Gen 2048 3-mer JSD (millibits ↓)", "Exposure Bias at 2 kb: 24L Lower at 100M"),
    ]
    for ax, (key, ylabel, title) in zip(axes.flat, panels):
        ax.plot([r["params"] for r in b12], [r[key] for r in b12], "-o", color="#1f77b4", lw=2.1, ms=6, label="12L CompleteP @ 2B")
        ax.plot([r["params"] for r in b24], [r[key] for r in b24], "-^", color="#d62728", lw=2.1, ms=6.5, label="24L CompleteP @ 2B")
        if key == "w6_gc":
            ax.axhline(0.036, color="black", linestyle=":", lw=1.3, label="Natural DNA")
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 50, 100])
        ax.set_xticklabels(["5M", "10M", "20M", "50M", "100M"])
        ax.set_xlabel("Model Parameters")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), fontsize=9.2)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "04_depth_tradeoff_12l_vs_24l_completep.png", bbox_inches="tight")
    plt.close(fig)


def fig05_bon_scaling():
    pt = REP / "posttrain-completep-12l-w1024-v1/stage1_decoding"
    bon = read_json(pt / "bon_seq_summary.json")["curves"]
    chunk = read_json(pt / "bon_chunk_full_n4_summary.json")
    ns = [1, 2, 4, 8]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    # Left: W6 GC drift
    axes[0].plot(ns, [bon["gc_only"][f"N={n}"]["distance_bins"]["W6_2560_3072"]["means"]["gc_abs_err"] for n in ns],
                 "--s", color="#ff7f0e", lw=2.0, ms=6.2, label="Seq Best-of-N (GC-only)")
    axes[0].plot(ns, [bon["full"][f"N={n}"]["distance_bins"]["W6_2560_3072"]["means"]["gc_abs_err"] for n in ns],
                 "-o", color="#1f77b4", lw=2.2, ms=6.5, label="Seq Best-of-N (Full bio reward)")
    axes[0].scatter([4], [chunk["distance_bins"]["W6_2560_3072"]["means"]["gc_abs_err"]],
                    marker="*", s=190, color="#2ca02c", edgecolor="black", lw=0.6, zorder=6, label="Chunk Best-of-4 (Full)")
    axes[0].axhline(0.036, color="black", linestyle=":", lw=1.2, label="Natural / Real 2048 ref")
    axes[0].set_xscale("log", base=2); axes[0].set_xticks(ns); axes[0].set_xticklabels([str(n) for n in ns])
    axes[0].set_xlabel("Candidate Rollouts (N)")
    axes[0].set_ylabel("W6 (2.5–3.0 kb) GC Drift ↓")
    axes[0].set_title("GC Drift vs. Inference-Time Search (N)")

    # Right: Gen 2048 3-mer JSD
    axes[1].plot(ns, [bon["gc_only"][f"N={n}"]["gen_prefix_2048"]["kmer3_jsd_bits"] * 1e3 for n in ns],
                 "--s", color="#ff7f0e", lw=2.0, ms=6.2)
    axes[1].plot(ns, [bon["full"][f"N={n}"]["gen_prefix_2048"]["kmer3_jsd_bits"] * 1e3 for n in ns],
                 "-o", color="#1f77b4", lw=2.2, ms=6.5)
    axes[1].scatter([4], [chunk["gen_prefix_2048"]["kmer3_jsd_bits"] * 1e3],
                    marker="*", s=190, color="#2ca02c", edgecolor="black", lw=0.6, zorder=6)
    axes[1].axhline(0.89, color="black", linestyle=":", lw=1.2)
    axes[1].set_xscale("log", base=2); axes[1].set_xticks(ns); axes[1].set_xticklabels([str(n) for n in ns])
    axes[1].set_xlabel("Candidate Rollouts (N)")
    axes[1].set_ylabel("Gen 2048 3-mer JSD (millibits ↓)")
    axes[1].set_title("3-mer Divergence vs. Inference-Time Search (N)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05), fontsize=8.4)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "05_posttrain_bon_scaling.png", bbox_inches="tight")
    plt.close(fig)


def fig06_method_comparison():
    base = read_json(REP / "bench-completep-12l-2b-v1/L12-w1024-d2000m/distance-diagnosis.json")
    s1 = REP / "posttrain-completep-12l-w1024-v1/stage1_decoding"
    s4 = REP / "posttrain-completep-12l-w1024-v1/stage4_eval"

    t09 = read_json(s1 / "temp09_summary.json")
    tp95 = read_json(s1 / "topp095_summary.json")
    bon8 = read_json(s1 / "bon_seq_summary.json")["curves"]["full"]["N=8"]
    ch4 = read_json(s1 / "bon_chunk_full_n4_summary.json")
    dpo_gc = read_json(s4 / "dpo_gc_only_b0p05/distance-diagnosis.json")
    dpo_f = read_json(s4 / "dpo_full_b0p05/distance-diagnosis.json")
    grpo = read_json(s4 / "grpo_full_kl0p1/distance-diagnosis.json")

    def extract(obj, is_diag_schema):
        if is_diag_schema:
            g2 = obj["diagnosis"]["gen_prefix_2048"]
            w6 = obj["distance_bins"]["W6_2560_3072"]["means"]["gc_abs_err"]
        else:
            g2 = obj["gen_prefix_2048"]
            w6 = obj["distance_bins"]["W6_2560_3072"]["means"]["gc_abs_err"]
        return {
            "w6_gc": w6,
            "jsd3": g2["kmer3_jsd_bits"] * 1e3,
            "rep8": g2["means"]["repeat_k8_density"],
            "ent4": g2["means"]["kmer4_entropy"],
        }

    items = [
        ("Base\nT=1.0", extract(base, True), "#666666"),
        ("T=0.90", extract(t09, False), "#d62728"),
        ("top_p\n0.95", extract(tp95, False), "#ff7f0e"),
        ("Seq\nBoN-8", extract(bon8, False), "#1f77b4"),
        ("Chunk\nBoN-4", extract(ch4, False), "#2ca02c"),
        ("DPO\nGC-only", extract(dpo_gc, True), "#9467bd"),
        ("DPO\nFull", extract(dpo_f, True), "#8c564b"),
        ("GRPO\nFull", extract(grpo, True), "#17becf"),
    ]
    labels = [x[0] for x in items]
    cols = [x[2] for x in items]
    xs = np.arange(len(items))

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2))
    specs = [
        ("w6_gc", "W6 (2.5–3.0 kb) GC Drift ↓", "Long-Range GC Drift", 0.036, "Natural DNA (0.036)"),
        ("jsd3", "Gen 2048 3-mer JSD (millibits ↓)", "Exposure-Bias 3-mer Divergence", 0.89, "Real 2048 Oracle (0.89)"),
        ("rep8", "8-mer Repeat Density (nat ≈ 0.030)", "Repeat Collapse Check", 0.0304, "Natural DNA (0.030)"),
        ("ent4", "4-mer Shannon Entropy (nat ≈ 7.24)", "Sequence Diversity Check", 7.237, "Natural DNA (7.24)"),
    ]
    for ax, (key, ylabel, title, ref_v, ref_lbl) in zip(axes.flat, specs):
        ys = [x[1][key] for x in items]
        ax.bar(xs, ys, color=cols, edgecolor="white", lw=0.7, width=0.68)
        ax.axhline(ref_v, color="black", linestyle="--", lw=1.3, label=ref_lbl)
        if key == "w6_gc":
            ax.set_ylim(0, 0.082)
            leg_loc = "upper right"
        elif key == "jsd3":
            ax.set_ylim(0, 7.1)
            leg_loc = "upper left"
        elif key == "rep8":
            ax.set_ylim(0, 0.068)
            leg_loc = "upper right"
        else:
            ax.set_ylim(6.75, 7.42)
            leg_loc = "upper left"
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.4)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc=leg_loc, fontsize=8.2)

    fig.tight_layout()
    fig.savefig(OUT / "06_posttrain_method_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig01_lr_transfer()
    fig02_completep_vs_mup_sp_2b()
    fig03_completep_broken_law()
    fig04_depth_tradeoff()
    fig05_bon_scaling()
    fig06_method_comparison()
    print("ALL_6_PAPER_FIGURES_BUILT_OK:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
