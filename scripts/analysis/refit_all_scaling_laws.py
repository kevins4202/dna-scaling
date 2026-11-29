"""Refit Stage-1 Chinchilla scaling law (full 42-cell pure-cosine 12L grid, no WSD) and Stage-2 Loss-to-Biology laws."""
import json
import pathlib
import numpy as np
from scipy.optimize import least_squares, curve_fit

ROOT = pathlib.Path(__file__).resolve().parents[2]
ARCH = ROOT / "reports/archive"
OUT = ARCH / "scaling-law-refit-v1"
OUT.mkdir(parents=True, exist_ok=True)

WIDTH_PARAMS_12L = {
    224: 5_223_358,
    320: 10_406_656,
    384: 14_828_288,
    448: 20_079_232,
    512: 26_094_880,
    768: 57_847_296,
    1024: 102_521_408,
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


def load_42_grid():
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
            rows[(w, d_m)] = {
                "cell": cell,
                "width": w,
                "N": float(WIDTH_PARAMS_12L[w]),
                "budget_m": d_m,
                "D": float(comp["processed_tokens"]),
                "L": load_val_nll(comp_f.parent),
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
        rows[(w, 100)] = {
            "cell": f"w{w}-d100m",
            "width": w,
            "N": float(WIDTH_PARAMS_12L[w]),
            "budget_m": 100,
            "D": float(comp["processed_tokens"]),
            "L": load_val_nll(cdir),
        }
    assert len(rows) == 42, len(rows)
    return [rows[k] for k in sorted(rows)]


def chinchilla_pred(params, N, D, fixed_E=None):
    if fixed_E is None:
        E, logA, logB, alpha, beta = params
    else:
        logA, logB, alpha, beta = params
        E = fixed_E
    return E + np.exp(logA - alpha * np.log(N)) + np.exp(logB - beta * np.log(D))


def fit_chinchilla(N, D, L, loss_fn="huber", f_scale=1e-3, fixed_E=None, n_starts=80, seed=6200):
    rng = np.random.default_rng(seed)
    best = None
    for i in range(n_starts):
        if fixed_E is None:
            x0 = np.array([
                rng.uniform(0.6, 1.15),
                rng.uniform(1.0, 12.0),
                rng.uniform(1.0, 14.0),
                rng.uniform(0.15, 0.8),
                rng.uniform(0.15, 0.8),
            ])
            lb = [0.0, -5.0, -5.0, 0.02, 0.02]
            ub = [1.198, 30.0, 30.0, 2.0, 2.0]
        else:
            x0 = np.array([
                rng.uniform(0.0, 10.0),
                rng.uniform(0.0, 12.0),
                rng.uniform(0.05, 0.7),
                rng.uniform(0.05, 0.7),
            ])
            lb = [-5.0, -5.0, 0.01, 0.01]
            ub = [30.0, 30.0, 2.0, 2.0]

        res = least_squares(
            lambda p: chinchilla_pred(p, N, D, fixed_E=fixed_E) - L,
            x0,
            bounds=(lb, ub),
            loss=loss_fn,
            f_scale=f_scale,
            max_nfev=4000,
        )
        if best is None or res.cost < best.cost:
            best = res

    p = best.x
    if fixed_E is None:
        E, logA, logB, alpha, beta = [float(v) for v in p]
    else:
        logA, logB, alpha, beta = [float(v) for v in p]
        E = float(fixed_E)
    pred = chinchilla_pred(p, N, D, fixed_E=fixed_E)
    resid = pred - L
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    max_abs = float(np.max(np.abs(resid)))
    r2 = float(1.0 - np.sum(resid ** 2) / np.sum((L - L.mean()) ** 2))
    a_opt = beta / (alpha + beta)
    b_opt = alpha / (alpha + beta)
    return {
        "E": E,
        "A": float(np.exp(logA)),
        "B": float(np.exp(logB)),
        "logA": logA,
        "logB": logB,
        "alpha": alpha,
        "beta": beta,
        "a_opt_N": float(a_opt),
        "b_opt_D": float(b_opt),
        "rmse": rmse,
        "mae": mae,
        "max_abs_err": max_abs,
        "r2": r2,
        "params_raw": [float(v) for v in p],
    }


def bootstrap_chinchilla(N, D, L, base_raw, n_boot=250, seed=6201):
    rng = np.random.default_rng(seed)
    n = len(L)
    lb = [0.0, -5.0, -5.0, 0.02, 0.02]
    ub = [1.198, 30.0, 30.0, 2.0, 2.0]
    samples = {k: [] for k in ["E", "alpha", "beta", "a_opt_N", "b_opt_D"]}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        res = least_squares(
            lambda p: chinchilla_pred(p, N[idx], D[idx]) - L[idx],
            base_raw,
            bounds=(lb, ub),
            loss="huber",
            f_scale=1e-3,
            max_nfev=2500,
        )
        E, _, _, al, be = res.x
        samples["E"].append(float(E))
        samples["alpha"].append(float(al))
        samples["beta"].append(float(be))
        samples["a_opt_N"].append(float(be / (al + be)))
        samples["b_opt_D"].append(float(al / (al + be)))
    return {
        k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for k, v in samples.items()
    }


def load_benchmarks():
    reg_full = json.loads((ARCH / "regulatory-bench-full-v1/summary.json").read_text())
    reg_by_ds = {
        m["dataset"]: m["spearman"]
        for m in reg_full["metrics"]
        if m["subset"] == "clean_2b"
    }
    reg_cos_all = json.loads((ARCH / "cos-bench-all-v1/regulatory-summary.json").read_text())
    reg_cos_mid = json.loads((ARCH / "cos-bench-2b-mid-v1/regulatory-summary.json").read_text())
    reg_d24 = json.loads((ARCH / "depth-24l-bench-v1/regulatory-summary.json").read_text())

    def read_one(folder, mid, group, width, params, bm, reg_src):
        cm = json.loads((folder / "coding-mutations.json").read_text())
        per = json.loads((folder / "periodicity.json").read_text())
        tn = json.loads((folder / "gtdb-test-nll.json").read_text())
        gs = json.loads((folder / "generation-structure.json").read_text())["generated"]
        if reg_src == "full":
            rm = {ds: reg_by_ds[ds][mid] for ds in reg_by_ds}
        else:
            rm = {ds: reg_src[mid][ds]["spearman_rho"] for ds in reg_src[mid]}
        return {
            "id": mid,
            "group": group,
            "width": width,
            "params": params,
            "budget_m": bm,
            "test_nll": float(tn["ordinary_nll"]),
            "syn_stop": float(cm["aurocs"]["syn_pos3_vs_nonsense_total_lp"]),
            "p3_excess": float(per["period3_excess_autocorr_mean"]),
            "gen_kmer4_ent": float(gs["kmer4_entropy_bits"]),
            "pos1_nll": float(cm["annotated_orf_codon_nll"]["pos1_nll"]),
            "pos2_nll": float(cm["annotated_orf_codon_nll"]["pos2_nll"]),
            "pos3_nll": float(cm["annotated_orf_codon_nll"]["pos3_wobble_nll"]),
            "syn_mis12": float(cm["aurocs"]["syn_pos3_vs_mis_pos12_total_lp"]),
            "syn_mis3": float(cm["aurocs"]["syn_pos3_vs_mis_pos3_total_lp"]),
            "fs_3bp": float(cm["aurocs"]["inframe_3bp_vs_frameshift_1bp_post_orf_mean_lp"]),
            "kosuri": float(rm["kosuri_protein"]),
            "lafleur": float(rm["lafleur3a"]),
            "urtecho": float(rm["urtecho3c"]),
            "hossain": float(rm["hossain3d"]),
            "yu": float(rm["yuS3"]),
        }

    models = []
    for w in [224, 320, 384, 448, 512]:
        mid = f"w{w}-d1000m"
        models.append(read_one(ARCH / "bio-bench-suite-v1" / mid, mid, "12L", w, WIDTH_PARAMS_12L[w], 1000, "full"))
    for mid, w, bm in [
        ("w224-d2000m", 224, 2000), ("w512-d2000m", 512, 2000),
        ("w768-d1000m", 768, 1000), ("w768-d2000m", 768, 2000),
        ("w1024-d50m", 1024, 50), ("w1024-d100m", 1024, 100),
        ("w1024-d250m", 1024, 250), ("w1024-d500m", 1024, 500),
        ("w1024-d1000m", 1024, 1000), ("w1024-d2000m", 1024, 2000),
    ]:
        rsrc = reg_cos_all if mid in reg_cos_all else "full"
        models.append(read_one(ARCH / "cos-bench-all-v1" / mid, mid, "12L", w, WIDTH_PARAMS_12L[w], bm, rsrc))
    for w in [320, 384, 448]:
        mid = f"w{w}-d2000m"
        models.append(read_one(ARCH / "cos-bench-2b-mid-v1" / mid, mid, "12L", w, WIDTH_PARAMS_12L[w], 2000, reg_cos_mid))
    for mid, w, params, bm in [
        ("sp24l-100m-d2000m", 704, 97_352_024, 2000),
        ("sp24l-250m-d1250m", 1024, 249_600_000, 1250),
    ]:
        models.append(read_one(ARCH / "depth-24l-bench-v1" / mid, mid, "24L-SP", w, params, bm, reg_d24))
    return models


def logistic4(x, a, b, k, x0):
    return a + (b - a) / (1.0 + np.exp(-k * (x - x0)))


def fit_stage2(models):
    m12 = [m for m in models if m["group"] == "12L"]
    sp97 = next(m for m in models if m["id"] == "sp24l-100m-d2000m")
    x = np.array([m["test_nll"] for m in m12])
    metrics = [
        ("Regime 1", "syn_stop"), ("Regime 1", "p3_excess"), ("Regime 1", "gen_kmer4_ent"),
        ("Regime 2", "pos2_nll"), ("Regime 2", "pos1_nll"), ("Regime 2", "pos3_nll"),
        ("Regime 2", "syn_mis12"), ("Regime 2", "syn_mis3"),
        ("Regime 3", "kosuri"),
        ("Regime 4", "fs_3bp"), ("Regime 4", "lafleur"), ("Regime 4", "urtecho"), ("Regime 4", "hossain"), ("Regime 4", "yu"),
    ]
    out = {}
    for reg_name, key in metrics:
        y = np.array([m[key] for m in m12])
        # Linear fit
        coef = np.polyfit(x, y, 1)
        ylin = np.polyval(coef, x)
        lin_r2 = float(1.0 - np.sum((y - ylin) ** 2) / np.sum((y - y.mean()) ** 2))
        lin_rmse = float(np.sqrt(np.mean((y - ylin) ** 2)))
        lin_pred_24l = float(np.polyval(coef, sp97["test_nll"]))

        # 4-param logistic sigmoid fit (multi-start)
        best_sig = None
        for k0 in [-150.0, -80.0, -40.0, 40.0, 80.0, 150.0]:
            for x0 in [1.205, 1.215, 1.225, 1.235]:
                try:
                    p0 = [float(y.min()), float(y.max()), k0, x0]
                    popt, _ = curve_fit(
                        logistic4, x, y, p0=p0,
                        bounds=([float(y.min()) - 0.5, float(y.min()) - 0.5, -500.0, 1.15],
                                [float(y.max()) + 0.5, float(y.max()) + 0.5, 500.0, 1.28]),
                        maxfev=12000,
                    )
                    yp = logistic4(x, *popt)
                    sse = float(np.sum((y - yp) ** 2))
                    if best_sig is None or sse < best_sig[0]:
                        best_sig = (sse, popt)
                except Exception:
                    pass
        if best_sig is not None:
            sse, popt = best_sig
            sig_r2 = float(1.0 - sse / np.sum((y - y.mean()) ** 2))
            sig_rmse = float(np.sqrt(sse / len(y)))
            sig_pred_24l = float(logistic4(sp97["test_nll"], *popt))
            lc = float(popt[3])
        else:
            sig_r2 = sig_rmse = sig_pred_24l = lc = None

        out[key] = {
            "regime": reg_name,
            "slope_per_nat": float(coef[0]),
            "lin_r2": lin_r2,
            "lin_rmse": lin_rmse,
            "sig_r2": sig_r2,
            "sig_rmse": sig_rmse,
            "sig_Lc": lc,
            "sp24l_97m_obs": float(sp97[key]),
            "sp24l_97m_lin_pred": lin_pred_24l,
            "sp24l_97m_sig_pred": sig_pred_24l,
        }
    return out


if __name__ == "__main__":
    rows = load_42_grid()
    N = np.array([r["N"] for r in rows])
    D = np.array([r["D"] for r in rows])
    L = np.array([r["L"] for r in rows])

    fit_huber = fit_chinchilla(N, D, L, loss_fn="huber", f_scale=1e-3, n_starts=100)
    fit_l2 = fit_chinchilla(N, D, L, loss_fn="linear", n_starts=100)
    fit_e084 = fit_chinchilla(N, D, L, loss_fn="huber", f_scale=1e-3, fixed_E=0.8434, n_starts=80)
    ci_huber = bootstrap_chinchilla(N, D, L, fit_huber["params_raw"], n_boot=250)

    # Out-of-sample extrapolation: train on 25 inner cells (w<=512, D<=1B), predict 17 outer cells
    inner = np.array([(r["width"] <= 512 and r["budget_m"] <= 1000) for r in rows])
    outer = ~inner
    assert inner.sum() == 25 and outer.sum() == 17
    fit_inner = fit_chinchilla(N[inner], D[inner], L[inner], loss_fn="huber", f_scale=1e-3, n_starts=100)
    pred_outer = chinchilla_pred(fit_inner["params_raw"], N[outer], D[outer])
    outer_resid = pred_outer - L[outer]
    extrap = {
        "n_train": int(inner.sum()),
        "n_test": int(outer.sum()),
        "train_rmse": fit_inner["rmse"],
        "outer_rmse": float(np.sqrt(np.mean(outer_resid ** 2))),
        "outer_mae": float(np.mean(np.abs(outer_resid))),
        "outer_max_abs": float(np.max(np.abs(outer_resid))),
        "w1024_d2000m_pred": float(chinchilla_pred(fit_inner["params_raw"], np.array([102_521_408.0]), np.array([2_000_000_000.0]))[0]),
        "w1024_d2000m_obs": float(next(r["L"] for r in rows if r["cell"] == "w1024-d2000m")),
    }

    # Fixed-2B width power-law fit: L(N) = L_inf + A / N^alpha for 12L muP vs 24L muP (5e-3)
    d2b_12 = [r for r in rows if r["budget_m"] == 2000]
    N12_2b = np.array([r["N"] for r in d2b_12])
    L12_2b = np.array([r["L"] for r in d2b_12])
    # Also compute log-linear slope on (L - E_huber) vs N for 12L vs 24L
    N24_2b = np.array([5_413_780, 10_331_804, 13_380_640, 20_657_960, 24_886_444, 58_514_884, 97_352_024], dtype=float)
    L24_2b = np.array([1.231227, 1.228461, 1.228156, 1.225072, 1.223602, 1.218476, 1.215288], dtype=float)
    slope_12_per_decade = float(np.polyfit(np.log10(N12_2b), L12_2b, 1)[0])
    slope_24_per_decade = float(np.polyfit(np.log10(N24_2b), L24_2b, 1)[0])

    # Stage 2 biological scaling laws
    models = load_benchmarks()
    stage2 = fit_stage2(models)

    summary = {
        "grid_42_huber": fit_huber,
        "grid_42_huber_ci95": ci_huber,
        "grid_42_l2": fit_l2,
        "grid_42_fixed_E_evo7b": fit_e084,
        "extrapolation_25_to_17": extrap,
        "fixed_2b_slopes_per_decade_N": {
            "12L_mup_3e3": slope_12_per_decade,
            "24L_mup_5e3": slope_24_per_decade,
        },
        "stage2_bio_laws": stage2,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("=== STAGE 1: FULL 42-CELL PURE-COSINE 12L CHINCHILLA FIT ===")
    for tag, f in [("Huber (42)", fit_huber), ("L2 (42)", fit_l2), ("Fixed E=0.8434 (42)", fit_e084)]:
        print(f"{tag:20s} | E={f['E']:.4f} A={f['A']:.3g} B={f['B']:.3g} alpha={f['alpha']:.4f} beta={f['beta']:.4f} | a(N)={f['a_opt_N']:.3f} b(D)={f['b_opt_D']:.3f} | RMSE={f['rmse']*1e3:.3f} m-nats Max={f['max_abs_err']*1e3:.3f} R2={f['r2']:.5f}")
    print("Bootstrap 95% CI (Huber):", {k: [round(v[0], 4), round(v[1], 4)] for k, v in ci_huber.items()})
    print(f"Extrapolation (25 inner -> 17 outer): train_RMSE={extrap['train_rmse']*1e3:.3f} m-nats | outer_RMSE={extrap['outer_rmse']*1e3:.3f} m-nats | outer_MAE={extrap['outer_mae']*1e3:.3f} m-nats | max={extrap['outer_max_abs']*1e3:.3f} m-nats")
    print(f"  w1024-d2000m (4x N, 2x D): predicted={extrap['w1024_d2000m_pred']:.5f} vs observed={extrap['w1024_d2000m_obs']:.5f} (err={(extrap['w1024_d2000m_pred']-extrap['w1024_d2000m_obs'])*1e3:+.2f} m-nats)")
    print(f"Fixed-2B slope (nats per 10x N): 12L muP (3e-3) = {slope_12_per_decade:.4f} | 24L muP (5e-3) = {slope_24_per_decade:.4f}")

    print("\n=== STAGE 2: LOSS-TO-BIOLOGY LAWS (18 PURE-COSINE 12L -> 24L SP 97M CHECK) ===")
    for k, v in stage2.items():
        sr2 = f"{v['sig_r2']:.4f}" if v['sig_r2'] is not None else "  None"
        slc = f"{v['sig_Lc']:.4f}" if v['sig_Lc'] is not None else "  None"
        sp = f"{v['sp24l_97m_sig_pred']:+.4f}" if v['sp24l_97m_sig_pred'] is not None else "   None"
        print(f"{v['regime']:8s} | {k:14s} | Lin R2={v['lin_r2']:.4f} | Sig R2={sr2} Lc={slc} | 24L97M obs={v['sp24l_97m_obs']:+.4f} lin_pred={v['sp24l_97m_lin_pred']:+.4f} sig_pred={sp}")
