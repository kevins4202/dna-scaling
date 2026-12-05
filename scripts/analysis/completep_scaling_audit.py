"""Fit Additive Chinchilla (5p) vs. Broken Power Law (5p, Caballero et al. 2023) strictly on the 30-cell
12L CompleteP + Bucket-1 grid (5.2M-26.1M x 50M-2B) and evaluate strict out-of-sample extrapolation on:
  - 12L CompleteP held-out larger scales (57.8M & 102.5M @ 2B)
  - 24L CompleteP depth ladder (5.4M-97.4M @ 2B)
"""
from __future__ import annotations
import json
import pathlib
import numpy as np
from scipy.optimize import least_squares

ROOT = pathlib.Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
OUT = REP / "completep-scaling-audit-v1"

WIDTH_PARAMS_12L = {
    224: 5_223_358,
    320: 10_406_656,
    384: 14_828_288,
    448: 20_079_232,
    512: 26_094_880,
    768: 57_847_296,
    1024: 102_521_408,
}
WIDTH_PARAMS_24L = {
    160: 5_413_780,
    256: 13_380_640,
    352: 24_886_444,
    544: 58_514_884,
    704: 97_352_024,
}


def read_val(comp_path: pathlib.Path) -> tuple[float, int]:
    d = json.loads(comp_path.read_text())
    val = d.get("final_validation_ordinary_nll")
    if val is None:
        v = d.get("final_validation_nll")
        val = v["ordinary_nll"] if isinstance(v, dict) else v
    toks = int(d["processed_tokens"])
    return float(val), toks


def load_completep_12l_32() -> dict[tuple[int, int], dict]:
    rows = {}
    for study in ["gtdb-completep-12l-grid-v1", "gtdb-completep-12l-2b-v1"]:
        for cf in sorted((REP / study).rglob("complete.json")):
            name = cf.parent.name
            if name.startswith("smoke-"):
                continue
            parts = name.split("-")
            w = int(parts[1][1:])
            d_m = int(parts[2][1:-1])
            val, toks = read_val(cf)
            rows[(w, d_m)] = {
                "layers": 12,
                "width": w,
                "params": WIDTH_PARAMS_12L[w],
                "budget_m": d_m,
                "tokens": toks,
                "val_nll": val,
                "source": study,
            }
    # Add w224 @ 250M (base_lr=5e-3 from p1-lr-v1) and w512 @ 250M (base_lr=5e-3 from p2-xfer-v1)
    for w, cf in [
        (224, REP / "gtdb-completep-p1-lr-v1/L12-w224/L12-w224-lr5e-3/complete.json"),
        (512, REP / "gtdb-completep-p2-xfer-v1/L12-w512/L12-w512-lr5e-3/complete.json"),
    ]:
        val, toks = read_val(cf)
        rows[(w, 250)] = {
            "layers": 12,
            "width": w,
            "params": WIDTH_PARAMS_12L[w],
            "budget_m": 250,
            "tokens": toks,
            "val_nll": val,
            "source": cf.parents[2].name,
        }
    assert len(rows) == 32, f"Expected 32 CompleteP 12L cells (30 fit + 2 heldout 2B), got {len(rows)}: {sorted(rows)}"
    return rows


def load_completep_24l_5() -> list[dict]:
    rows = []
    for w, params in sorted(WIDTH_PARAMS_24L.items()):
        cf = REP / f"gtdb-completep-24l-2b-v1/L24-w{w}/L24-w{w}-d2000m/complete.json"
        val, toks = read_val(cf)
        rows.append({"layers": 24, "width": w, "params": params, "budget_m": 2000, "tokens": toks, "val_nll": val})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    grid12 = load_completep_12l_32()
    rows24 = load_completep_24l_5()

    train30 = [grid12[k] for k in sorted(grid12) if k[0] <= 512]
    test12_2b = [grid12[k] for k in sorted(grid12) if k[0] > 512]
    assert len(train30) == 30 and len(test12_2b) == 2

    N_tr = np.array([r["params"] for r in train30], dtype=float)
    D_tr = np.array([r["tokens"] for r in train30], dtype=float)
    L_tr = np.array([r["val_nll"] for r in train30], dtype=float)

    N_te = np.array([r["params"] for r in test12_2b], dtype=float)
    D_te = np.array([r["tokens"] for r in test12_2b], dtype=float)
    L_te = np.array([r["val_nll"] for r in test12_2b], dtype=float)

    N_24 = np.array([r["params"] for r in rows24], dtype=float)
    D_24 = np.array([r["tokens"] for r in rows24], dtype=float)
    L_24 = np.array([r["val_nll"] for r in rows24], dtype=float)

    rng = np.random.default_rng(6200)

    # 1. Additive Chinchilla (5p)
    best_ch = None
    for _ in range(150):
        x0 = np.array([rng.uniform(0.5, 1.1), rng.uniform(0, 10), rng.uniform(0, 10), rng.uniform(0.05, 0.5), rng.uniform(0.05, 0.5)])
        res = least_squares(
            lambda p: (p[0] + np.exp(p[1] - p[3] * np.log(N_tr)) + np.exp(p[2] - p[4] * np.log(D_tr))) - L_tr,
            x0,
            bounds=([0.0, -10, -10, 0.01, 0.01], [1.185, 30, 30, 2.0, 2.0]),
            max_nfev=5000,
        )
        if best_ch is None or res.cost < best_ch.cost:
            best_ch = res
    pch = best_ch.x
    ch_pred = lambda N, D: pch[0] + np.exp(pch[1] - pch[3] * np.log(N)) + np.exp(pch[2] - pch[4] * np.log(D))

    # 2. Broken Power Law (5p, Caballero et al. 2023, E fixed at Evo2-7B 0.8434)
    E_fixed = 0.8434
    best_br = None
    for _ in range(150):
        x0 = np.array([rng.uniform(1.26, 1.30), rng.uniform(-2, 4), rng.uniform(0.1, 0.9), rng.uniform(-2, 4), rng.uniform(0.1, 1.1)])
        fn = lambda p, N, D: E_fixed + (p[0] - E_fixed) / (
            1.0 + 1.0 / (np.exp(p[1]) * (N / 1e7) ** (-p[2]) + np.exp(p[3]) * (D / 1e9) ** (-p[4]))
        )
        res = least_squares(
            lambda p: fn(p, N_tr, D_tr) - L_tr,
            x0,
            bounds=([1.25, -15, 0.01, -15, 0.01], [1.35, 15, 2.0, 15, 2.0]),
            max_nfev=5000,
        )
        if best_br is None or res.cost < best_br.cost:
            best_br = res
    pbr = best_br.x
    br_pred = lambda N, D: E_fixed + (pbr[0] - E_fixed) / (
        1.0 + 1.0 / (np.exp(pbr[1]) * (N / 1e7) ** (-pbr[2]) + np.exp(pbr[3]) * (D / 1e9) ** (-pbr[4]))
    )

    def metrics(y_true, y_pred):
        err = y_pred - y_true
        rmse = float(np.sqrt(np.mean(err ** 2)))
        r2 = float(1.0 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)) if len(y_true) > 1 else None
        return {
            "rmse_mloss": rmse * 1e3,
            "mae_mloss": float(np.mean(np.abs(err))) * 1e3,
            "r2": r2,
            "errors_mloss": [float(e * 1e3) for e in err],
            "preds": [float(v) for v in y_pred],
            "obs": [float(v) for v in y_true],
        }

    alpha_br, beta_br = float(pbr[2]), float(pbr[4])
    summary = {
        "train30_cells": train30,
        "heldout_12l_2b": test12_2b,
        "heldout_24l_2b": rows24,
        "chinchilla_5p": {
            "params": {"E": float(pch[0]), "logA": float(pch[1]), "logB": float(pch[2]), "alpha": float(pch[3]), "beta": float(pch[4])},
            "train30": metrics(L_tr, ch_pred(N_tr, D_tr)),
            "heldout_12l_2b": metrics(L_te, ch_pred(N_te, D_te)),
            "heldout_24l_2b": metrics(L_24, ch_pred(N_24, D_24)),
        },
        "broken_power_law_5p": {
            "params": {
                "E_fixed": E_fixed,
                "L_hi": float(pbr[0]),
                "log_cN": float(pbr[1]),
                "alpha": alpha_br,
                "log_cD": float(pbr[3]),
                "beta": beta_br,
                "N_opt_exp": beta_br / (alpha_br + beta_br),
                "D_opt_exp": alpha_br / (alpha_br + beta_br),
            },
            "train30": metrics(L_tr, br_pred(N_tr, D_tr)),
            "heldout_12l_2b": metrics(L_te, br_pred(N_te, D_te)),
            "heldout_24l_2b": metrics(L_24, br_pred(N_24, D_24)),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("=== COMPLETEP 30-CELL FIT -> HELD-OUT EXTRAPOLATION ===")
    print("Chinchilla 5p params:", summary["chinchilla_5p"]["params"])
    print("  train30 RMSE (m-loss):", round(summary["chinchilla_5p"]["train30"]["rmse_mloss"], 2), "R2:", round(summary["chinchilla_5p"]["train30"]["r2"], 4))
    print("  12L heldout 58M,103M@2B errs (m-loss):", [round(x, 2) for x in summary["chinchilla_5p"]["heldout_12l_2b"]["errors_mloss"]], "RMSE:", round(summary["chinchilla_5p"]["heldout_12l_2b"]["rmse_mloss"], 2))
    print("Broken Power Law 5p params:", summary["broken_power_law_5p"]["params"])
    print("  train30 RMSE (m-loss):", round(summary["broken_power_law_5p"]["train30"]["rmse_mloss"], 2), "R2:", round(summary["broken_power_law_5p"]["train30"]["r2"], 4))
    print("  12L heldout 58M,103M@2B errs (m-loss):", [round(x, 2) for x in summary["broken_power_law_5p"]["heldout_12l_2b"]["errors_mloss"]], "RMSE:", round(summary["broken_power_law_5p"]["heldout_12l_2b"]["rmse_mloss"], 2))
    print("  24L 5M..97M@2B errs (m-loss):", [round(x, 2) for x in summary["broken_power_law_5p"]["heldout_24l_2b"]["errors_mloss"]])


if __name__ == "__main__":
    main()
