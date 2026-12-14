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
    ch_p = ch["params"]
    br_p = br["params"]

    def pred_ch(N, D):
        return ch_p["E"] + np.exp(ch_p["logA"] - ch_p["alpha"] * np.log(N)) + np.exp(ch_p["logB"] - ch_p["beta"] * np.log(D))

    def pred_br(N, D):
        u = np.exp(br_p["log_cN"]) * (N / 1e7) ** (-br_p["alpha"]) + np.exp(br_p["log_cD"]) * (D / 1e9) ** (-br_p["beta"])
        return br_p["E_fixed"] + (br_p["L_hi"] - br_p["E_fixed"]) * (u / (1.0 + u))

    A_br = np.exp(br_p["log_cN"]) * (1e7 ** br_p["alpha"])
    B_br = np.exp(br_p["log_cD"]) * (1e9 ** br_p["beta"])
    al, be = br_p["alpha"], br_p["beta"]

    def br_opt(C):
        N = ((al * A_br / (be * B_br)) * ((C / 6.0) ** be)) ** (1.0 / (al + be))
        D = (C / 6.0) / N
        u = A_br * (N ** -al) + B_br * (D ** -be)
        return br_p["E_fixed"] + (br_p["L_hi"] - br_p["E_fixed"]) * u / (1.0 + u)

    def ch_opt(C):
        A, B = np.exp(ch_p["logA"]), np.exp(ch_p["logB"])
        a, b = ch_p["alpha"], ch_p["beta"]
        N = ((a * A / (b * B)) * ((C / 6.0) ** b)) ** (1.0 / (a + b))
        D = (C / 6.0) / N
        return ch_p["E"] + A * (N ** -a) + B * (D ** -b)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))

    # Left: Obs vs. Pred on 5M-26M -> held-out 12L (58M, 103M) + 24L (5M-97M)
    ax = axes[0]
    lo, hi = 1.186, 1.268
    ax.plot([lo, hi], [lo, hi], "--", color="black", lw=1.2, label="Perfect prediction")
    ax.scatter(ch["train30"]["obs"], ch["train30"]["preds"], s=24, marker="s", color="#b0b0b0", alpha=0.50, edgecolor="none", label="Chinchilla fit (30 runs)")
    ax.scatter(br["train30"]["obs"], br["train30"]["preds"], s=26, marker="o", color="#8ab8e6", alpha=0.65, edgecolor="none", label="Broken Law fit (30 runs)")
    ax.scatter(ch["heldout_12l_2b"]["obs"], ch["heldout_12l_2b"]["preds"], s=68, marker="s", color="#555555", edgecolor="black", lw=0.7, zorder=5, label="Chinchilla held-out 12L (2)")
    ax.scatter(ch["heldout_24l_2b"]["obs"], ch["heldout_24l_2b"]["preds"], s=58, marker="^", color="#888888", edgecolor="black", lw=0.6, zorder=5, label="Chinchilla held-out 24L (5)")
    ax.scatter(br["heldout_12l_2b"]["obs"], br["heldout_12l_2b"]["preds"], s=74, marker="o", color="#1f77b4", edgecolor="black", lw=0.8, zorder=6, label="Broken Law held-out 12L (2)")
    ax.scatter(br["heldout_24l_2b"]["obs"], br["heldout_24l_2b"]["preds"], s=68, marker="^", color="#ff7f0e", edgecolor="black", lw=0.7, zorder=6, label="Broken Law held-out 24L (5)")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed GTDB Validation Loss (NLL)")
    ax.set_ylabel("Predicted GTDB Validation Loss (NLL)")
    ax.set_title("Held-Out Extrapolation (7 CompleteP Runs)")
    ax.legend(loc="upper left", fontsize=7.0)

    # Right: Compute frontier extrapolation to Evo2-7B
    ax = axes[1]
    C_grid = np.geomspace(1e15, 2e23, 300)
    ax.plot(C_grid, [ch_opt(c) for c in C_grid], "--", color="#555555", lw=1.8, label="Chinchilla compute frontier")
    ax.plot(C_grid, [br_opt(c) for c in C_grid], "-", color="#1f77b4", lw=2.1, label="Broken Law compute frontier")

    tr = audit["train30_cells"]
    ho = audit["heldout_12l_2b"]
    ho24 = audit["heldout_24l_2b"]
    ax.scatter([6.0 * r["params"] * r["tokens"] for r in tr], [r["val_nll"] for r in tr],
               s=22, color="#8ab8e6", alpha=0.75, edgecolor="#1f77b4", lw=0.3, zorder=3, label="12L fit (5M–26M)")
    ax.scatter([6.0 * r["params"] * r["tokens"] for r in ho], [r["val_nll"] for r in ho],
               s=62, color="#1f77b4", edgecolor="black", lw=0.8, zorder=5, label="Held-out 12L 2B (58M, 103M)")
    ax.scatter([6.0 * r["params"] * r["tokens"] for r in ho24], [r["val_nll"] for r in ho24],
               s=56, marker="^", color="#ff7f0e", edgecolor="black", lw=0.7, zorder=5, label="Held-out 24L 2B (5M–97M)")

    N_e, D_e = 6_481_059_584.0, 2.4e12
    C_e = 6.0 * N_e * D_e
    obs_e = 0.8434
    p_br_e = pred_br(N_e, D_e)
    p_ch_e = pred_ch(N_e, D_e)
    ax.scatter([C_e], [p_ch_e], marker="s", s=64, facecolors="white", edgecolors="#444444", lw=1.5, zorder=6, label=f"Chinchilla @ Evo2-7B ({p_ch_e:.3f})")
    ax.scatter([C_e], [p_br_e], marker="D", s=62, facecolors="white", edgecolors="#1f77b4", lw=1.6, zorder=6, label=f"Broken Law @ Evo2-7B ({p_br_e:.3f})")
    ax.scatter([C_e], [obs_e], marker="*", s=195, color="#d62728", edgecolor="black", lw=0.7, zorder=7, label=f"Evo2-7B observed ({obs_e:.3f}, ref)")
    ax.axhline(obs_e, color="#d62728", linestyle=":", lw=1.0, alpha=0.65)
    ax.set_xscale("log")
    ax.set_xlim(8e14, 4e23)
    ax.set_ylim(0.80, 1.30)
    ax.set_xlabel("Pretraining Compute 6ND (FLOPs)")
    ax.set_ylabel("GTDB Validation Loss (NLL)")
    ax.set_title("Frontier Extrapolation to Evo2-7B (6.48B, 2.4T)")
    ax.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.90, edgecolor="none")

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

    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.05))
    panels = [
        ("test_nll", "Test Loss (NLL ↓)", "Test Loss"),
        ("kosuri", "Expression Correlation (ρ ↑)", "Gene Expression (Kosuri)"),
        ("w6_gc", "3 kb GC Drift ↓", "3 kb GC Drift"),
        ("gen2048_jsd", "Self-Gen 3-mer JSD (mbits ↓)", "2 kb Exposure Bias"),
    ]
    for ax, (key, ylabel, title) in zip(axes.flat, panels):
        ax.plot([r["params"] for r in b12], [r[key] for r in b12], "-o", color="#1f77b4", lw=2.0, ms=5.4, label="12L CompleteP @ 2B")
        ax.plot([r["params"] for r in b24], [r[key] for r in b24], "-^", color="#d62728", lw=2.0, ms=5.8, label="24L CompleteP @ 2B")
        if key == "w6_gc":
            ax.axhline(0.036, color="black", linestyle=":", lw=1.3, label="Natural DNA")
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 50, 100])
        ax.set_xticklabels(["5M", "10M", "20M", "50M", "100M"], fontsize=8.8)
        ax.set_xlabel("Parameters", fontsize=9.2)
        ax.set_ylabel(ylabel, fontsize=9.0)
        ax.set_title(title, fontsize=10.2)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06), fontsize=9.4)
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=1.2)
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
        ("Chunk\nBoN-4", extract(ch4, False), "#2ca02c"),
        ("DPO\nGC-only", extract(dpo_gc, True), "#9467bd"),
        ("DPO\nFull", extract(dpo_f, True), "#8c564b"),
        ("GRPO\nFull", extract(grpo, True), "#17becf"),
    ]
    labels = [x[0] for x in items]
    cols = [x[2] for x in items]
    xs = np.arange(len(items))

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 5.5))
    specs = [
        ("w6_gc", "3 kb GC Drift (nat ≈ 0.036)", "Long-Range GC Drift (2.5–3.0 kb)", 0.036, "Natural DNA (0.036)"),
        ("jsd3", "Self-Gen 3-mer JSD (millibits ↓)", "Exposure-Bias 3-mer Divergence", 0.89, "Real 2 kb Prefix (0.89)"),
        ("rep8", "8-mer Repeat Rate (nat ≈ 0.030)", "Repeat Collapse Check", 0.0304, "Natural DNA (0.030)"),
        ("ent4", "4-mer Diversity / Entropy (nat ≈ 7.24)", "Sequence Diversity Check", 7.237, "Natural DNA (7.24)"),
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


def fig07_completep_broken_law_only():
    audit = read_json(REP / "completep-scaling-audit-v1/summary.json")
    br = audit["broken_power_law_5p"]
    br_p = br["params"]

    A_br = np.exp(br_p["log_cN"]) * (1e7 ** br_p["alpha"])
    B_br = np.exp(br_p["log_cD"]) * (1e9 ** br_p["beta"])
    al, be = br_p["alpha"], br_p["beta"]

    def br_opt(C):
        N = ((al * A_br / (be * B_br)) * ((C / 6.0) ** be)) ** (1.0 / (al + be))
        D = (C / 6.0) / N
        u = A_br * (N ** -al) + B_br * (D ** -be)
        return br_p["E_fixed"] + (br_p["L_hi"] - br_p["E_fixed"]) * u / (1.0 + u)

    def pred_br(N, D):
        u = np.exp(br_p["log_cN"]) * (N / 1e7) ** (-al) + np.exp(br_p["log_cD"]) * (D / 1e9) ** (-be)
        return br_p["E_fixed"] + (br_p["L_hi"] - br_p["E_fixed"]) * u / (1.0 + u)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.2, 3.7), gridspec_kw={"width_ratios": [1.22, 1.0]})
    C_grid = np.geomspace(1e15, 2e23, 300)
    axL.plot(C_grid, [br_opt(c) for c in C_grid], "-", color="#1f77b4", lw=2.1, label="Broken Law compute frontier")

    tr = audit["train30_cells"]
    ho = audit["heldout_12l_2b"]
    ho24 = audit["heldout_24l_2b"]
    axL.scatter([6.0 * r["params"] * r["tokens"] for r in tr], [r["val_nll"] for r in tr],
                s=26, color="#8ab8e6", alpha=0.82, edgecolor="#1f77b4", lw=0.35, zorder=3, label="12L fit (5M–26M)")
    axL.scatter([6.0 * r["params"] * r["tokens"] for r in ho], [r["val_nll"] for r in ho],
                s=66, color="#1f77b4", edgecolor="black", lw=0.85, zorder=5, label="Held-out 12L 2B (58M, 103M)")
    axL.scatter([6.0 * r["params"] * r["tokens"] for r in ho24], [r["val_nll"] for r in ho24],
                s=62, marker="^", color="#ff7f0e", edgecolor="black", lw=0.75, zorder=5, label="Held-out 24L 2B (5M–97M)")

    N_e, D_e = 6_481_059_584.0, 2.4e12
    C_e = 6.0 * N_e * D_e
    obs_e = 0.8434
    p_e = pred_br(N_e, D_e)
    axL.scatter([C_e], [p_e], marker="D", s=60, facecolors="white", edgecolors="#1f77b4", lw=1.6, zorder=6, label=f"Broken Law @ Evo2-7B ({p_e:.3f})")
    axL.scatter([C_e], [obs_e], marker="*", s=205, color="#d62728", edgecolor="black", lw=0.7, zorder=7, label=f"Evo2-7B observed ({obs_e:.3f}, ref)")
    axL.axhline(obs_e, color="#d62728", linestyle=":", lw=1.0, alpha=0.6)
    axL.annotate("Evo2-7B\n(6.48B, ref)", xy=(C_e, obs_e), xytext=(C_e * 0.012, 0.86),
                 fontsize=8.2, color="#a81d1d", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#a81d1d", lw=0.9))

    axL.set_xscale("log")
    axL.set_xlim(8e14, 4e23)
    axL.set_ylim(0.80, 1.30)
    axL.set_xlabel("Pretraining Compute 6ND (FLOPs)")
    axL.set_ylabel("GTDB Validation Loss (NLL)")
    axL.set_title("Compute Frontier: 12L/24L Grid → Evo2-7B")
    axL.legend(loc="lower left", fontsize=7.4)

    # Right: Observed vs. Predicted NLL for 30 fit + 7 held-out CompleteP models (12L + 24L)
    lo, hi = 1.186, 1.268
    axR.plot([lo, hi], [lo, hi], "--", color="black", lw=1.1, label="y = x (perfect)")
    axR.scatter(br["train30"]["obs"], br["train30"]["preds"], s=28, color="#8ab8e6", edgecolor="#1f77b4", lw=0.35, label="30 Fit 12L (5M–26M)")
    axR.scatter(br["heldout_12l_2b"]["obs"], br["heldout_12l_2b"]["preds"], s=68, color="#1f77b4", edgecolor="black", lw=0.85, zorder=5, label="Held-out 12L 2B (2)")
    axR.scatter(br["heldout_24l_2b"]["obs"], br["heldout_24l_2b"]["preds"], s=64, marker="^", color="#ff7f0e", edgecolor="black", lw=0.75, zorder=5, label="Held-out 24L 2B (5)")
    axR.set_xlim(lo, hi); axR.set_ylim(lo, hi)
    axR.set_xlabel("Observed Validation Loss (NLL)")
    axR.set_ylabel("Predicted Validation Loss (NLL)")
    axR.set_title("Held-Out 7-Model Fit (RMSE 3.35 mloss, R² = 0.924)")
    axR.legend(loc="upper left", fontsize=7.6)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "07_completep_broken_law_only.png", bbox_inches="tight")
    plt.close(fig)


def load_completep_12l_32():
    rows = []
    for study in ["bench-completep-12l-grid-zeroshot-v1", "bench-completep-12l-2b-v1"]:
        sdir = REP / study
        reg = read_json(sdir / "regulatory-summary.json")
        for mdir in sorted(p for p in sdir.iterdir() if p.is_dir() and (p / "complete.json").exists()):
            comp = read_json(mdir / "complete.json")
            cm = read_json(mdir / "coding-mutations.json")
            tn = float(read_json(mdir / "gtdb-test-nll.json")["ordinary_nll"])
            kos = float(reg[mdir.name]["kosuri_protein"]["spearman_rho"])
            rows.append({
                "id": mdir.name,
                "w": int(comp["width"]),
                "nll": tn,
                "syn_stop": float(cm["aurocs"]["syn_pos3_vs_nonsense_total_lp"]),
                "syn_mis12": float(cm["aurocs"]["syn_pos3_vs_mis_pos12_total_lp"]),
                "kosuri": kos,
                "fs1": -float(cm["class_stats"]["frameshift_1bp"]["mean_delta_post_mut_mean_logp"]) * 1e3,
                "del3": -float(cm["class_stats"]["inframe_3bp_del"]["mean_delta_post_mut_mean_logp"]) * 1e3,
                "pos1_nll": float(cm["annotated_orf_codon_nll"]["pos1_nll"]),
                "pos2_nll": float(cm["annotated_orf_codon_nll"]["pos2_nll"]),
                "pos3_nll": float(cm["annotated_orf_codon_nll"]["pos3_wobble_nll"]),
            })
    assert len(rows) == 32, len(rows)
    return rows


def fig08_three_regimes_2x2():
    from scipy.optimize import curve_fit

    w_params = {224: 5.2, 320: 10.4, 384: 14.8, 448: 20.1, 512: 26.1, 768: 57.8, 1024: 102.5}
    w_list = sorted(w_params)
    cmap = plt.cm.viridis(np.linspace(0.08, 0.92, len(w_list)))
    w_col = {w: c for w, c in zip(w_list, cmap)}

    rows = load_completep_12l_32()
    xs = np.array([r["nll"] for r in rows])
    xgrid = np.linspace(xs.min() - 0.0025, xs.max() + 0.0025, 200)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))

    def style_ax(ax, title, ylabel, ylim):
        ax.set_xlim(1.264, 1.182)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_xlabel("GTDB Test Loss (NLL, better →)", fontsize=9.6)
        ax.set_ylabel(ylabel, fontsize=9.4)

    # Panel 1: Early Saturation (Syn/Stop)
    ax = axes[0, 0]
    style_ax(ax, "Regime 1: Early Saturation (Stop Edits)", "Silent vs. Stop AUROC", (0.94, 1.00))
    ax.axhline(float(np.mean([r["syn_stop"] for r in rows])), color="#555555", linestyle="--", lw=1.3, alpha=0.7, zorder=1)
    for w in w_list:
        sub = [r for r in rows if r["w"] == w]
        ax.scatter([r["nll"] for r in sub], [r["syn_stop"] for r in sub], s=36, color=w_col[w], label=f"{w_params[w]:g}M")

    # Panel 2: Steady Linear Scaling (Syn/Mis12)
    ax = axes[0, 1]
    style_ax(ax, "Regime 2: Linear Scaling (Amino-Acid Edits)", "Silent vs. Amino-Acid Edit AUROC", (0.405, 0.535))
    ys = np.array([r["syn_mis12"] for r in rows])
    coef = np.polyfit(xs, ys, 1)
    ax.plot(xgrid, np.polyval(coef, xgrid), "--", color="#555555", lw=1.5, zorder=1)
    for w in w_list:
        sub = [r for r in rows if r["w"] == w]
        ax.scatter([r["nll"] for r in sub], [r["syn_mis12"] for r in sub], s=36, color=w_col[w])

    # Panel 3: Threshold Emergence (Kosuri)
    ax = axes[1, 0]
    style_ax(ax, "Regime 3: Threshold Emergence (Gene Expression)", "Kosuri Expression (Spearman ρ)", (0.27, 0.69))
    ys = np.array([r["kosuri"] for r in rows])
    popt, _ = curve_fit(lambda t, a, b, k, t0: a + (b - a) / (1.0 + np.exp(-k * (t - t0))),
                        -xs, ys, p0=[0.35, 0.63, 120.0, -1.229], maxfev=20000)
    ax.plot(xgrid, popt[0] + (popt[1] - popt[0]) / (1.0 + np.exp(-popt[2] * (-xgrid - popt[3]))),
            "--", color="#555555", lw=1.5, zorder=1)
    for w in w_list:
        sub = [r for r in rows if r["w"] == w]
        ax.scatter([r["nll"] for r in sub], [r["kosuri"] for r in sub], s=36, color=w_col[w])

    # Panel 4: Deletions (1-base Linear vs. 3-base Threshold)
    ax = axes[1, 1]
    style_ax(ax, "Deletions: 1-Base Linear vs. 3-Base Threshold", "Post-Deletion Penalty (milli-logp/base)", (-1.0, 38.0))
    y_fs = np.array([r["fs1"] for r in rows])
    y_d3 = np.array([r["del3"] for r in rows])
    c_fs = np.polyfit(xs, y_fs, 1)
    p_d3, _ = curve_fit(lambda t, a, b, k, t0: a + (b - a) / (1.0 + np.exp(-k * (t - t0))),
                        -xs, y_d3, p0=[0.13, 5.1, 80.0, -1.207], maxfev=20000)
    ax.plot(xgrid, np.polyval(c_fs, xgrid), "--", color="#1f77b4", lw=1.5)
    s1 = ax.scatter(xs, y_fs, s=34, marker="o", color="#1f77b4", alpha=0.92)
    ax.plot(xgrid, p_d3[0] + (p_d3[1] - p_d3[0]) / (1.0 + np.exp(-p_d3[2] * (-xgrid - p_d3[3]))),
            "-", color="#d95f02", lw=1.7)
    s2 = ax.scatter(xs, y_d3, s=38, marker="^", color="#d95f02", alpha=0.94)
    ax.legend([s1, s2], ["1-base deletion (Linear)", "3-base deletion (Threshold)"], loc="upper left", fontsize=8.4)

    handles_top, labels_top = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles_top, labels_top, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.02), fontsize=8.6, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.8, w_pad=1.8)
    fig.savefig(OUT / "08_three_regimes_2x2.png", bbox_inches="tight")
    plt.close(fig)


def fig09_gc_drift_completep_evo2():
    bins = ["W1_0_512", "W2_512_1024", "W3_1024_1536", "W4_1536_2048", "W5_2048_2560", "W6_2560_3072"]
    xlabels = ["0–0.5", "0.5–1.0", "1.0–1.5", "1.5–2.0", "2.0–2.5", "2.5–3.0"]
    xs = np.arange(len(bins))

    models = [
        ("12L 5.2M @ 2B", REP / "bench-completep-12l-2b-v1/L12-w224-d2000m/distance-diagnosis.json", "#440154", "o", "-"),
        ("12L 26.1M @ 2B", REP / "bench-completep-12l-2b-v1/L12-w512-d2000m/distance-diagnosis.json", "#21918c", "s", "-"),
        ("12L 102.5M @ 2B", REP / "bench-completep-12l-2b-v1/L12-w1024-d2000m/distance-diagnosis.json", "#3b528b", "^", "-"),
        ("Evo2-7B (6.48B, ref)", REP / "bench-evo2-7b-v1/evo2-7b-base/distance-diagnosis.json", "#d62728", "*", "--"),
    ]
    d0 = read_json(models[0][1])
    nat = [d0["distance_bins"][b]["natural_means"]["gc_abs_err"] for b in bins]

    fig, ax = plt.subplots(figsize=(6.0, 4.3))
    for lbl, p, col, mk, ls in models:
        d = read_json(p)
        ys = [d["distance_bins"][b]["means"]["gc_abs_err"] for b in bins]
        ms = 9.0 if mk == "*" else 6.2
        ax.plot(xs, ys, linestyle=ls, marker=mk, color=col, lw=2.0, ms=ms, label=lbl)
    ax.plot(xs, nat, ":", color="black", lw=1.7, label="Natural DNA")
    ax.set_xticks(xs); ax.set_xticklabels(xlabels)
    ax.set_ylim(0.030, 0.088)
    ax.set_xlabel("Generated Distance from Prompt (kb)")
    ax.set_ylabel("Mean |GC − Prompt GC|")
    ax.set_title("GC Composition Drift vs. Distance")
    ax.legend(loc="upper left", ncol=2, fontsize=7.9)
    fig.tight_layout()
    fig.savefig(OUT / "09_gc_drift_completep_evo2.png", bbox_inches="tight")
    plt.close(fig)


def fig10_diagnosis_jsd_completep_evo2():
    keys = ["nat_prefix_2048", "nat_prefix_512", "nat_prefix_128", "nat_prefix_32", "gen_prefix_2048"]
    xlabels = ["Real 2048", "Real 512", "Real 128", "Real 32", "Gen 2048"]
    models = [
        ("12L 5.2M @ 2B", REP / "bench-completep-12l-2b-v1/L12-w224-d2000m/distance-diagnosis.json", "#440154"),
        ("12L 26.1M @ 2B", REP / "bench-completep-12l-2b-v1/L12-w512-d2000m/distance-diagnosis.json", "#21918c"),
        ("12L 102.5M @ 2B", REP / "bench-completep-12l-2b-v1/L12-w1024-d2000m/distance-diagnosis.json", "#3b528b"),
        ("Evo2-7B (6.48B, ref)", REP / "bench-evo2-7b-v1/evo2-7b-base/distance-diagnosis.json", "#d62728"),
    ]
    xs = np.arange(len(keys))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    for (lbl, p, col), off in zip(models, offsets):
        d = read_json(p)
        ys = [d["diagnosis"][k]["kmer3_jsd_bits"] * 1e3 for k in keys]
        ax.bar(xs + off, ys, width=w, color=col, edgecolor="white", lw=0.5, label=lbl)
    ax.axvline(3.5, color="#444444", linestyle="--", lw=1.3)
    ax.set_xticks(xs); ax.set_xticklabels(xlabels)
    ax.set_ylim(0.0, 2.85)
    ax.set_ylabel("3-mer JSD at [2048:2560] (millibits)")
    ax.set_title("Context Length vs. Exposure Bias (3-mer JSD)")
    ax.legend(loc="upper left", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(OUT / "10_diagnosis_jsd_completep_evo2.png", bbox_inches="tight")
    plt.close(fig)


def fig11_completep_val_loss_vs_tokens():
    audit = read_json(REP / "completep-scaling-audit-v1/summary.json")
    tr = audit["train30_cells"]
    ho = audit["heldout_12l_2b"]
    w_labels = {224: "5.2M", 320: "10.4M", 384: "14.8M", 448: "20.1M", 512: "26.1M", 768: "57.8M", 1024: "102.5M"}
    widths = [224, 320, 384, 448, 512]
    colors = plt.cm.viridis(np.linspace(0.08, 0.82, len(widths)))

    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    for w, col in zip(widths, colors):
        pts = sorted((r["budget_m"], r["val_nll"]) for r in tr if r["width"] == w)
        xs, ys = zip(*pts)
        ax.plot(xs, ys, "-o", color=col, lw=1.9, ms=4.8, label=w_labels[w])
    ho_cols = {768: "#2166ac", 1024: "#053061"}
    for r in sorted(ho, key=lambda x: x["width"]):
        w = r["width"]
        ax.scatter([r["budget_m"]], [r["val_nll"]], marker="D", s=54, color=ho_cols[w],
                   edgecolor="black", lw=0.6, zorder=6, label=f"{w_labels[w]} (2B)")
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 250, 500, 1000, 2000])
    ax.set_xticklabels(["50M", "100M", "250M", "500M", "1B", "2B"])
    ax.set_xlabel("Training Tokens")
    ax.set_ylabel("GTDB Validation Loss (NLL)")
    ax.set_title("CompleteP 12L Validation Loss vs. Token Budget")
    ax.legend(ncol=2, loc="lower left", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(OUT / "11_completep_val_loss_vs_tokens.png", bbox_inches="tight")
    plt.close(fig)


def fig12_completep_codon_pos_nll():
    rows = load_completep_12l_32()
    xs = np.array([r["nll"] for r in rows])
    xgrid = np.linspace(xs.min() - 0.002, xs.max() + 0.002, 100)

    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    for key, col, lbl, mk in [
        ("pos2_nll", "#d62728", "Position 2 (amino-acid critical)", "o"),
        ("pos1_nll", "#1f77b4", "Position 1", "s"),
        ("pos3_nll", "#2ca02c", "Position 3 (mostly redundant)", "^"),
    ]:
        ys = np.array([r[key] for r in rows])
        ax.scatter(xs, ys, s=36, color=col, marker=mk, alpha=0.88, edgecolor="white", lw=0.45, label=lbl)
        coef = np.polyfit(xs, ys, 1)
        ax.plot(xgrid, np.polyval(coef, xgrid), "--", color=col, lw=1.4, alpha=0.85)
    ax.invert_xaxis()
    ax.set_xlabel("GTDB Test Loss (NLL, better →)")
    ax.set_ylabel("3-Base Word Position Loss (NLL)")
    ax.set_title("CompleteP 12L Position Loss Scaling (32 Checkpoints)")
    ax.legend(loc="upper right", fontsize=8.4)
    fig.tight_layout()
    fig.savefig(OUT / "12_completep_codon_pos_nll.png", bbox_inches="tight")
    plt.close(fig)


def fig13_completep_pareto_frontier():
    audit = read_json(REP / "completep-scaling-audit-v1/summary.json")
    tr = audit["train30_cells"]
    ho = audit["heldout_12l_2b"]
    w_labels = {224: "5.2M", 320: "10.4M", 384: "14.8M", 448: "20.1M", 512: "26.1M", 768: "57.8M", 1024: "102.5M"}
    widths = [224, 320, 384, 448, 512]
    colors = plt.cm.viridis(np.linspace(0.08, 0.82, len(widths)))

    fig, ax = plt.subplots(figsize=(6.0, 4.1))
    all_pts = []
    for w, col in zip(widths, colors):
        pts = sorted((6.0 * r["params"] * r["tokens"], r["val_nll"]) for r in tr if r["width"] == w)
        xs, ys = zip(*pts)
        ax.plot(xs, ys, "-o", color=col, lw=1.9, ms=4.8, label=w_labels[w])
        all_pts.extend(pts)
    ho_cols = {768: "#2166ac", 1024: "#053061"}
    for r in sorted(ho, key=lambda x: x["width"]):
        w = r["width"]
        pt = (6.0 * r["params"] * r["tokens"], r["val_nll"])
        ax.scatter([pt[0]], [pt[1]], marker="D", s=54, color=ho_cols[w],
                   edgecolor="black", lw=0.65, zorder=6, label=f"{w_labels[w]} (2B)")
        all_pts.append(pt)

    # True lower convex hull in (log10(C), val_nll) space
    pts_log = sorted((np.log10(c), l, c) for c, l in all_pts)
    hull = []
    for p in pts_log:
        while len(hull) >= 2:
            x1, y1, _ = hull[-2]
            x2, y2, _ = hull[-1]
            x3, y3, _ = p
            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    # Keep strictly decreasing loss prefix of the lower hull
    pareto = []
    best_y = float("inf")
    for _, l, c in hull:
        if l < best_y:
            pareto.append((c, l))
            best_y = l
    px, py = zip(*pareto)
    ax.plot(px, py, "--", color="black", lw=1.8, zorder=7, label="Pareto frontier")

    ax.set_xscale("log")
    ax.set_xlabel("Training Compute (6ND FLOPs)")
    ax.set_ylabel("GTDB Validation Loss (NLL)")
    ax.set_title("CompleteP 12L Compute-Optimal Pareto Frontier (32 Runs)")
    ax.legend(ncol=2, loc="lower left", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(OUT / "13_completep_pareto_frontier.png", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig01_lr_transfer()
    fig02_completep_vs_mup_sp_2b()
    fig03_completep_broken_law()
    fig04_depth_tradeoff()
    fig05_bon_scaling()
    fig06_method_comparison()
    fig07_completep_broken_law_only()
    fig08_three_regimes_2x2()
    fig09_gc_drift_completep_evo2()
    fig10_diagnosis_jsd_completep_evo2()
    fig11_completep_val_loss_vs_tokens()
    fig12_completep_codon_pos_nll()
    fig13_completep_pareto_frontier()
    print("ALL_13_PAPER_FIGURES_BUILT_OK:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
