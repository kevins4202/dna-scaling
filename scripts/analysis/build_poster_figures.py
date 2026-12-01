"""Generate standalone bare-bones poster & paper figures organized into column/section subfolders.

Strict minimalist style: clean axes, data, compact legend, short title.
Zero in-plot commentary, zero callout boxes, zero footnotes/caveats.
"""
import json
import pathlib
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, least_squares

ROOT = pathlib.Path(__file__).resolve().parents[2]
ARCH = ROOT / "reports/archive"
FIG = ROOT / "poster_and_paper/figures"

COL1 = FIG / "col1_loss_scaling"
COL2 = FIG / "col2_four_regimes"
COL3 = FIG / "col3_long_range_diagnosis"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": False,
    "legend.fontsize": 8.8,
    "figure.dpi": 250,
})

WIDTH_PARAMS_12L = {
    224: 5_223_358,
    320: 10_406_656,
    384: 14_828_288,
    448: 20_079_232,
    512: 26_094_880,
    768: 57_847_296,
    1024: 102_521_408,
}
WIDTH_LABELS_12L = {
    224: "5.2M",
    320: "10.4M",
    384: "14.8M",
    448: "20.1M",
    512: "26.1M",
    768: "57.8M",
    1024: "102.5M",
}
WIDTH_PARAMS_24L = {
    160: 5_413_780,
    224: 10_331_804,
    256: 13_380_640,
    320: 20_657_960,
    352: 24_886_444,
    544: 58_514_884,
    704: 97_352_024,
}


def load_val_nll(cell_dir: pathlib.Path) -> float:
    evs = sorted(
        cell_dir.glob("eval-step*-validation.json"),
        key=lambda p: int(p.name.split("step")[1].split("-")[0]),
    )
    if evs:
        return float(json.loads(evs[-1].read_text())["evaluation"]["ordinary_nll"])
    comp = json.loads((cell_dir / "complete.json").read_text())
    v = comp["final_validation_nll"]
    return float(v["ordinary_nll"] if isinstance(v, dict) else v)


def load_12l_grid():
    rows = {}
    for src in [
        ARCH / "gtdb-official-mup-grid-v1",
        ARCH / "gtdb-official-mup-ext-v1",
        ARCH / "gtdb-official-mup-cos-v1",
        ARCH / "gtdb-official-mup-2b-mid-v1",
    ]:
        for comp_f in sorted(src.rglob("complete.json")):
            cell = comp_f.parent.name
            if "wsd" in cell.lower():
                continue
            w = int(cell.split("-")[0][1:])
            d_m = int(cell.split("-")[1][1:-1])
            comp = json.loads(comp_f.read_text())
            tokens = int(comp["processed_tokens"])
            rows[(w, d_m)] = {
                "width": w,
                "params": WIDTH_PARAMS_12L[w],
                "budget_m": d_m,
                "tokens": tokens,
                "flops": 6.0 * WIDTH_PARAMS_12L[w] * tokens,
                "val_nll": load_val_nll(comp_f.parent),
            }
    lr2 = ARCH / "gtdb-official-mup-lr-transfer-v2"
    for w in [224, 512]:
        matches = [
            p.parent
            for p in (lr2 / f"w{w}").rglob("complete.json")
            if "3e3" in p.parent.name or "3e-3" in p.parent.name
        ]
        cdir = matches[0]
        comp = json.loads((cdir / "complete.json").read_text())
        tokens = int(comp["processed_tokens"])
        rows[(w, 100)] = {
            "width": w,
            "params": WIDTH_PARAMS_12L[w],
            "budget_m": 100,
            "tokens": tokens,
            "flops": 6.0 * WIDTH_PARAMS_12L[w] * tokens,
            "val_nll": load_val_nll(cdir),
        }
    assert len(rows) == 42, len(rows)
    return rows


def load_24l_mup_2b():
    rows = []
    for w, params in WIDTH_PARAMS_24L.items():
        cdir = ARCH / f"gtdb-24l-mup-2b-v1/w{w}/w{w}-d2000m"
        comp = json.loads((cdir / "complete.json").read_text())
        tokens = int(comp["processed_tokens"])
        rows.append({
            "width": w,
            "params": params,
            "tokens": tokens,
            "flops": 6.0 * params * tokens,
            "val_nll": load_val_nll(cdir),
        })
    return rows


def load_24l_500m_lr():
    p = ARCH / "gtdb-24l-mup-500m-lr-v1"
    out = []
    for name, lr in [("w256-lr1e3", 1.0e-3), ("w256-lr15e4", 1.5e-3), ("w256-lr25e4", 2.5e-3)]:
        c = json.loads((p / name / "complete.json").read_text())
        out.append((lr, float(c["final_validation_ordinary_nll"])))
    return out


def load_24l_sp():
    p100 = ARCH / "gtdb-100m-v1/100m-lr1e-3/eval-step61035-validation.json"
    d100 = json.loads(p100.read_text())
    return [{
        "label": "24L SP 97M @ 2B",
        "params": 97_352_024,
        "tokens": int(d100["processed_tokens"]),
        "flops": 6.0 * 97_352_024 * int(d100["processed_tokens"]),
        "val_nll": float(d100["evaluation"]["ordinary_nll"]),
    }]


def load_all_27_benchmarks():
    reg_full = json.loads((ARCH / "regulatory-bench-full-v1/summary.json").read_text())
    kosuri_full = next(m["spearman"] for m in reg_full["metrics"] if m["dataset"] == "kosuri_protein" and m["subset"] == "clean_2b")
    reg_cos_all = json.loads((ARCH / "cos-bench-all-v1/regulatory-summary.json").read_text())
    reg_cos_mid = json.loads((ARCH / "cos-bench-2b-mid-v1/regulatory-summary.json").read_text())
    reg_d24 = json.loads((ARCH / "depth-24l-bench-v1/regulatory-summary.json").read_text())
    reg_b24 = json.loads((ARCH / "bench-24l-mup-2b-v1/regulatory-summary.json").read_text())

    def read_model(folder, mid, group, width, params, bm, kosuri):
        cm = json.loads((folder / "coding-mutations.json").read_text())
        tn = json.loads((folder / "gtdb-test-nll.json").read_text())
        cn = cm["annotated_orf_codon_nll"]
        return {
            "id": mid,
            "group": group,
            "width": width,
            "params": params,
            "budget_m": bm,
            "test_nll": float(tn["ordinary_nll"]),
            "syn_stop": float(cm["aurocs"]["syn_pos3_vs_nonsense_total_lp"]),
            "syn_mis12": float(cm["aurocs"]["syn_pos3_vs_mis_pos12_total_lp"]),
            "fs_3bp": float(cm["aurocs"]["inframe_3bp_vs_frameshift_1bp_post_orf_mean_lp"]),
            "pos1_nll": float(cn["pos1_nll"]),
            "pos2_nll": float(cn["pos2_nll"]),
            "pos3_nll": float(cn["pos3_wobble_nll"]),
            "kosuri": float(kosuri),
        }

    models = []
    for w in [224, 320, 384, 448, 512]:
        mid = f"w{w}-d1000m"
        models.append(read_model(ARCH / "bio-bench-suite-v1" / mid, mid, "12L", w, WIDTH_PARAMS_12L[w], 1000, kosuri_full[mid]))
    for mid, w, bm in [
        ("w224-d2000m", 224, 2000), ("w512-d2000m", 512, 2000),
        ("w768-d1000m", 768, 1000), ("w768-d2000m", 768, 2000),
        ("w1024-d50m", 1024, 50), ("w1024-d100m", 1024, 100),
        ("w1024-d250m", 1024, 250), ("w1024-d500m", 1024, 500),
        ("w1024-d1000m", 1024, 1000), ("w1024-d2000m", 1024, 2000),
    ]:
        kval = reg_cos_all[mid]["kosuri_protein"]["spearman_rho"] if mid in reg_cos_all else kosuri_full[mid]
        models.append(read_model(ARCH / "cos-bench-all-v1" / mid, mid, "12L", w, WIDTH_PARAMS_12L[w], bm, kval))
    for w in [320, 384, 448]:
        mid = f"w{w}-d2000m"
        models.append(read_model(ARCH / "cos-bench-2b-mid-v1" / mid, mid, "12L", w, WIDTH_PARAMS_12L[w], 2000, reg_cos_mid[mid]["kosuri_protein"]["spearman_rho"]))
    for w, params in WIDTH_PARAMS_24L.items():
        mid = f"w{w}-d2000m"
        models.append(read_model(ARCH / "bench-24l-mup-2b-v1" / mid, mid, "24L-muP", w, params, 2000, reg_b24[mid]["kosuri_protein"]["spearman_rho"]))
    for mid, w, params, bm in [
        ("sp24l-100m-d2000m", 704, 97_352_024, 2000),
    ]:
        models.append(read_model(ARCH / "depth-24l-bench-v1" / mid, mid, "24L-SP", w, params, bm, reg_d24[mid]["kosuri_protein"]["spearman_rho"]))
    assert len(models) == 26, len(models)
    return models


def logistic4(x, a, b, c, d):
    return a + (b - a) / (1.0 + np.exp(-c * (x - d)))


def build_col1(grid):
    COL1.mkdir(parents=True, exist_ok=True)
    for old in list(COL1.glob("*.png")):
        if old.name != "00_stripedhyena2_arch.png":
            old.unlink()
    widths = sorted(WIDTH_PARAMS_12L.keys())
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(widths)))

    # 01: Val Loss vs Token Budget (42 pure-cosine runs)
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    for w, col in zip(widths, colors):
        pts = sorted((r["tokens"] / 1e6, r["val_nll"]) for (ww, _), r in grid.items() if ww == w)
        xs, ys = zip(*pts)
        ax.plot(xs, ys, "-o", color=col, lw=1.9, ms=4.8, label=WIDTH_LABELS_12L[w])
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 250, 500, 1000, 2000])
    ax.set_xticklabels(["50M", "100M", "250M", "500M", "1B", "2B"])
    ax.set_xlabel("Training Tokens")
    ax.set_ylabel("GTDB Validation Loss (NLL)")
    ax.set_title("Validation Loss vs. Token Budget (42 Runs)")
    ax.legend(ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(COL1 / "01_val_loss_vs_tokens.png", bbox_inches="tight")
    plt.close(fig)

    # 02: Compute-Optimal Pareto Frontier (42 pure-cosine runs)
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    all_c, all_l = [], []
    for w, col in zip(widths, colors):
        pts = sorted((r["flops"], r["val_nll"]) for (ww, _), r in grid.items() if ww == w)
        xs, ys = zip(*pts)
        all_c.extend(xs); all_l.extend(ys)
        ax.plot(xs, ys, "-o", color=col, lw=1.7, ms=4.4, alpha=0.88, label=WIDTH_LABELS_12L[w])
    pts_sorted = sorted(zip(np.log10(all_c), all_l))
    hull = []
    for p in pts_sorted:
        while len(hull) >= 2:
            x1, y1 = hull[-2]; x2, y2 = hull[-1]; x3, y3 = p
            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    ax.plot([10 ** p[0] for p in hull], [p[1] for p in hull], "--", color="black", lw=1.8, label="Pareto frontier")
    ax.set_xscale("log")
    ax.set_xlabel("Training Compute (6ND FLOPs)")
    ax.set_ylabel("GTDB Validation Loss (NLL)")
    ax.set_title("Compute-Optimal Frontier (42 Runs)")
    ax.legend(ncol=2, loc="lower left", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(COL1 / "02_compute_optimal_frontier.png", bbox_inches="tight")
    plt.close(fig)

    # 03: Out-of-Sample Extrapolation — Fit ONLY on 30 small cells (5M-26M x 50M-2B), Test on 12 held-out (58M, 103M)
    train_rows = [grid[k] for k in sorted(grid) if k[0] <= 512]
    test_rows = [grid[k] for k in sorted(grid) if k[0] > 512]
    assert len(train_rows) == 30 and len(test_rows) == 12

    N_tr = np.array([r["params"] for r in train_rows], dtype=float)
    D_tr = np.array([r["tokens"] for r in train_rows], dtype=float)
    L_tr = np.array([r["val_nll"] for r in train_rows], dtype=float)
    N_te = np.array([r["params"] for r in test_rows], dtype=float)
    D_te = np.array([r["tokens"] for r in test_rows], dtype=float)
    L_te = np.array([r["val_nll"] for r in test_rows], dtype=float)

    rng = np.random.default_rng(6200)
    best_ch = None
    for _ in range(100):
        x0 = np.array([rng.uniform(0.5, 1.1), rng.uniform(0, 10), rng.uniform(0, 10), rng.uniform(0.05, 0.5), rng.uniform(0.05, 0.5)])
        res = least_squares(lambda p: (p[0] + np.exp(p[1] - p[3] * np.log(N_tr)) + np.exp(p[2] - p[4] * np.log(D_tr))) - L_tr,
                            x0, bounds=([0.0, -10, -10, 0.01, 0.01], [1.198, 30, 30, 2.0, 2.0]), max_nfev=4000)
        if best_ch is None or res.cost < best_ch.cost:
            best_ch = res
    pch = best_ch.x
    pred_ch_tr = pch[0] + np.exp(pch[1] - pch[3] * np.log(N_tr)) + np.exp(pch[2] - pch[4] * np.log(D_tr))
    pred_ch_te = pch[0] + np.exp(pch[1] - pch[3] * np.log(N_te)) + np.exp(pch[2] - pch[4] * np.log(D_te))

    E_fixed = 0.8434
    best_br = None
    for _ in range(100):
        x0 = np.array([rng.uniform(1.26, 1.30), rng.uniform(-2, 4), rng.uniform(0.1, 0.9), rng.uniform(-2, 4), rng.uniform(0.1, 1.1)])
        fn = lambda p, N, D: E_fixed + (p[0] - E_fixed) / (1.0 + 1.0 / (np.exp(p[1]) * (N / 1e7) ** (-p[2]) + np.exp(p[3]) * (D / 1e9) ** (-p[4])))
        res = least_squares(lambda p: fn(p, N_tr, D_tr) - L_tr, x0, bounds=([1.25, -15, 0.01, -15, 0.01], [1.35, 15, 2.0, 15, 2.0]), max_nfev=4000)
        if best_br is None or res.cost < best_br.cost:
            best_br = res
    pbr = best_br.x
    pred_br_tr = E_fixed + (pbr[0] - E_fixed) / (1.0 + 1.0 / (np.exp(pbr[1]) * (N_tr / 1e7) ** (-pbr[2]) + np.exp(pbr[3]) * (D_tr / 1e9) ** (-pbr[4])))
    pred_br_te = E_fixed + (pbr[0] - E_fixed) / (1.0 + 1.0 / (np.exp(pbr[1]) * (N_te / 1e7) ** (-pbr[2]) + np.exp(pbr[3]) * (D_te / 1e9) ** (-pbr[4])))

    fig, ax = plt.subplots(figsize=(5.6, 4.3))
    lo, hi = 1.195, 1.267
    ax.plot([lo, hi], [lo, hi], "--", color="black", lw=1.3, label="Perfect prediction")
    ax.scatter(L_tr, pred_ch_tr, s=30, marker="s", color="#b0b0b0", alpha=0.55, edgecolor="none", label="Chinchilla fit (5M–26M)")
    ax.scatter(L_tr, pred_br_tr, s=32, marker="o", color="#8ab8e6", alpha=0.65, edgecolor="none", label="Broken Power Law fit (5M–26M)")
    ax.scatter(L_te, pred_ch_te, s=64, marker="s", color="#555555", edgecolor="black", lw=0.7, zorder=5, label="Chinchilla held-out (58M, 103M)")
    ax.scatter(L_te, pred_br_te, s=68, marker="o", color="#1f77b4", edgecolor="black", lw=0.7, zorder=6, label="Broken Power Law held-out (58M, 103M)")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed GTDB Validation Loss (NLL)")
    ax.set_ylabel("Predicted GTDB Validation Loss (NLL)")
    ax.set_title("Held-Out Extrapolation: Fit 5M–26M → Test 58M–103M")
    ax.legend(loc="upper left", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(COL1 / "03_chinchilla_vs_broken_law.png", bbox_inches="tight")
    plt.close(fig)


def build_col2(models):
    COL2.mkdir(parents=True, exist_ok=True)
    for old in list(COL2.glob("*.png")):
        old.unlink()
    m12 = [m for m in models if m["group"] == "12L"]
    assert len(m12) == 18, len(m12)

    widths = sorted(WIDTH_PARAMS_12L.keys())
    cmap = {w: col for w, col in zip(widths, plt.cm.viridis(np.linspace(0.08, 0.92, len(widths))))}
    x12 = np.array([m["test_nll"] for m in m12])
    xgrid = np.linspace(min(x12) - 0.004, max(x12) + 0.004, 200)

    specs = [
        ("01_regime1_early_saturation.png", "syn_stop", "Synonymous vs. Stop AUROC", "Regime 1: Early-Saturated Syntax", (0.94, 1.002), None),
        ("02_regime2_universal_collapse.png", "syn_mis12", "Synonymous vs. Missense (pos 1–2) AUROC", "Regime 2: Monotonic Loss Collapse", (0.425, 0.545), "linear"),
        ("03_regime3_sigmoid_kosuri.png", "kosuri", "Kosuri Expression (Spearman ρ)", "Regime 3: Sharp Sigmoid Emergence", (0.18, 0.72), "sigmoid"),
        ("04_regime4_inverse_scaling.png", "fs_3bp", "In-Frame 3-bp vs. 1-bp Frameshift AUROC", "Regime 4: Apparent Inverse Scaling", (0.91, 1.005), "sigmoid"),
    ]

    def draw_panel(ax, key, ylabel, title, ylim, fit_kind):
        y12 = np.array([m[key] for m in m12])
        if fit_kind == "linear":
            coef = np.polyfit(x12, y12, 1)
            ax.plot(xgrid, np.polyval(coef, xgrid), "--", color="#555555", lw=1.4, zorder=2)
        elif fit_kind == "sigmoid":
            best = None
            for k0 in [-150.0, -80.0, 80.0, 150.0]:
                for x0 in [1.21, 1.22, 1.23]:
                    try:
                        popt, _ = curve_fit(logistic4, x12, y12, p0=[float(y12.min()), float(y12.max()), k0, x0], maxfev=20000)
                        sse = float(np.sum((y12 - logistic4(x12, *popt)) ** 2))
                        if best is None or sse < best[0]:
                            best = (sse, popt)
                    except Exception:
                        pass
            if best:
                ax.plot(xgrid, logistic4(xgrid, *best[1]), "--", color="#555555", lw=1.4, zorder=2)
        for w in widths:
            sub = [m for m in m12 if m["width"] == w]
            ax.scatter([m["test_nll"] for m in sub], [m[key] for m in sub],
                       color=cmap[w], s=56, edgecolor="white", lw=0.55, zorder=4, label=WIDTH_LABELS_12L[w])
        ax.invert_xaxis()
        ax.set_ylim(*ylim)
        ax.set_xlabel("GTDB Test Loss (NLL, better →)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    # 00: Combined 2x2 grid
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8))
    for ax, (_, key, ylabel, title, ylim, fk) in zip(axes.flat, specs):
        draw_panel(ax, key, ylabel, title, ylim, fk)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.03), fontsize=8.6)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(COL2 / "00_four_regimes_grid_2x2.png", bbox_inches="tight")
    plt.close(fig)

    # 01..04: Individual standalone plots
    for fname, key, ylabel, title, ylim, fk in specs:
        fig, ax = plt.subplots(figsize=(5.8, 4.3))
        draw_panel(ax, key, ylabel, title, ylim, fk)
        loc = "lower left" if key in ("fs_3bp", "syn_stop") else ("lower right" if key == "kosuri" else "upper left")
        ax.legend(ncol=2, loc=loc, fontsize=8.0)
        fig.tight_layout()
        fig.savefig(COL2 / fname, bbox_inches="tight")
        plt.close(fig)

    # 05: Codon position NLL decomposition (pos1, pos2, pos3 wobble) across all 18 12L models
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    order = np.argsort(x12)[::-1]
    xs = x12[order]
    for key, col, lbl, mk in [
        ("pos2_nll", "#d62728", "Codon Pos 2 (amino-acid critical)", "o"),
        ("pos1_nll", "#1f77b4", "Codon Pos 1", "s"),
        ("pos3_nll", "#2ca02c", "Codon Pos 3 (wobble)", "^"),
    ]:
        ys = np.array([m12[i][key] for i in order])
        ax.scatter(xs, ys, s=42, color=col, marker=mk, alpha=0.9, edgecolor="white", lw=0.45, label=lbl)
        coef = np.polyfit(xs, ys, 1)
        ax.plot(xgrid, np.polyval(coef, xgrid), "--", color=col, lw=1.4, alpha=0.85)
    ax.invert_xaxis()
    ax.set_xlabel("GTDB Test Loss (NLL, better →)")
    ax.set_ylabel("Annotated ORF Codon-Position Loss (NLL)")
    ax.set_title("Codon Position Loss Scaling (Pos 1, 2, 3)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(COL2 / "05_codon_pos_nll_decomposition.png", bbox_inches="tight")
    plt.close(fig)


def build_col3():
    COL3.mkdir(parents=True, exist_ok=True)
    for old in list(COL3.glob("*.png")):
        old.unlink()
    rdd = ARCH / "realism-distance-diag-v1"

    series = [
        (rdd / "w224-d2000m/analysis.json", "5.2M @ 2B", "#440154", "o"),
        (rdd / "w512-d2000m/analysis.json", "26.1M @ 2B", "#21918c", "s"),
        (rdd / "w1024-d2000m/analysis.json", "102.5M @ 2B", "#3b528b", "^"),
    ]
    data = [(json.loads(p.read_text()), lbl, col, mk) for p, lbl, col, mk in series]
    bins = ["W1_0_512", "W2_512_1024", "W3_1024_1536", "W4_1536_2048", "W5_2048_2560", "W6_2560_3072"]
    xlabels = ["0–0.5", "0.5–1.0", "1.0–1.5", "1.5–2.0", "2.0–2.5", "2.5–3.0"]
    xs = np.arange(len(bins))

    # 01: GC Drift vs Distance
    fig, ax = plt.subplots(figsize=(5.8, 4.1))
    for d, lbl, col, mk in data:
        ax.plot(xs, [d["distance_bins"][b]["means"]["gc_abs_err"] for b in bins],
                f"-{mk}", color=col, lw=2.2, ms=6.2, label=lbl)
    ax.plot(xs, [data[0][0]["distance_bins"][b]["natural_means"]["gc_abs_err"] for b in bins],
            ":", color="black", lw=1.6, label="Natural DNA")
    ax.set_ylim(0.030, 0.066)
    ax.set_xticks(xs); ax.set_xticklabels(xlabels)
    ax.set_xlabel("Generated Distance from Prompt (kb)")
    ax.set_ylabel("Mean |GC − Prompt GC|")
    ax.set_title("GC Composition Drift vs. Distance")
    ax.legend(ncol=2, loc="upper left", fontsize=8.4)
    fig.tight_layout()
    fig.savefig(COL3 / "01_gc_drift_vs_distance.png", bbox_inches="tight")
    plt.close(fig)

    # 02: 3-mer JSD vs Distance
    fig, ax = plt.subplots(figsize=(5.8, 4.1))
    for d, lbl, col, mk in data:
        ax.plot(xs, [d["distance_bins"][b]["kmer3_jsd_bits"] * 1e3 for b in bins],
                f"-{mk}", color=col, lw=2.2, ms=6.2, label=lbl)
    ax.set_ylim(0.0, 3.2)
    ax.set_xticks(xs); ax.set_xticklabels(xlabels)
    ax.set_xlabel("Generated Distance from Prompt (kb)")
    ax.set_ylabel("3-mer JSD (millibits)")
    ax.set_title("3-mer Distribution Drift vs. Distance")
    ax.legend(loc="upper left", fontsize=8.6)
    fig.tight_layout()
    fig.savefig(COL3 / "02_kmer3_jsd_vs_distance.png", bbox_inches="tight")
    plt.close(fig)

    # 03: Structure Gap vs Distance
    fig, ax = plt.subplots(figsize=(5.8, 4.1))
    for d, lbl, col, mk in data:
        ax.plot(xs, [d["distance_bins"][b]["structure_gap_score"] for b in bins],
                f"-{mk}", color=col, lw=2.2, ms=6.2, label=lbl)
    ax.set_ylim(0.06, 0.21)
    ax.set_xticks(xs); ax.set_xticklabels(xlabels)
    ax.set_xlabel("Generated Distance from Prompt (kb)")
    ax.set_ylabel("9-Feature Structure Gap Score")
    ax.set_title("Composite Structural Drift vs. Distance")
    ax.legend(loc="upper left", fontsize=8.6)
    fig.tight_layout()
    fig.savefig(COL3 / "03_structure_gap_vs_distance.png", bbox_inches="tight")
    plt.close(fig)

    # 04 & 05: 5-Condition Causal Diagnosis (GC Drift and 3-mer JSD standalone)
    conds = ["nat_prefix_2048", "nat_prefix_512", "nat_prefix_128", "nat_prefix_32", "gen_prefix_2048"]
    clabels = ["Real 2048", "Real 512", "Real 128", "Real 32", "Gen 2048"]
    x = np.arange(len(conds))
    wbar = 0.24
    offsets = np.linspace(-wbar, wbar, len(data))

    for fname, metric_fn, ylabel, title, ylim in [
        ("04_diagnosis_gc_drift.png", lambda c: c["means"]["gc_abs_err"], "Mean |GC − Prompt GC| at [2048:2560]", "Context Length vs. Exposure Bias (GC Drift)", (0.0, 0.095)),
        ("05_diagnosis_kmer3_jsd.png", lambda c: c["kmer3_jsd_bits"] * 1e3, "3-mer JSD at [2048:2560] (millibits)", "Context Length vs. Exposure Bias (3-mer JSD)", (0.0, 3.6)),
    ]:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for offset, (d, lbl, col, _) in zip(offsets, data):
            ax.bar(x + offset, [metric_fn(d["diagnosis"][c]) for c in conds],
                   width=wbar, color=col, edgecolor="white", lw=0.6, label=lbl)
        ax.axvline(3.5, color="#444444", linestyle="--", lw=1.2)
        ax.set_ylim(*ylim)
        ax.set_xticks(x); ax.set_xticklabels(clabels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8.6)
        fig.tight_layout()
        fig.savefig(COL3 / fname, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    for p in list(FIG.glob("*.png")):
        p.unlink()
    grid = load_12l_grid()
    models = load_all_27_benchmarks()
    build_col1(grid)
    build_col2(models)
    build_col3()
    print("ALL_PURE_12L_POSTER_FIGURES_BUILT_OK")
    for sub in [COL1, COL2, COL3]:
        print(sub.name, "->", sorted(p.name for p in sub.glob("*.png")))
