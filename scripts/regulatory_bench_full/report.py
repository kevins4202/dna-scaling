"""Compare all completed checkpoints in regulatory-bench-full-v1 (+ 3 reused baselines) on common 2B clean subset."""
import collections
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
STUDY = "regulatory-bench-full-v1"
OUT = ROOT / "reports" / STUDY
DATA = ROOT / "data" / STUDY


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p: Path):
    return json.loads(p.read_text())


def rows(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines()]


def corr(a, b):
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return float(spearmanr(a, b).statistic)


def interval(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return [float(v) for v in np.quantile(x, [0.025, 0.975])] if x else None


def main() -> None:
    manifest = read(OUT / "models.json")
    mh = sha(OUT / "models.json")
    audit = read(OUT / "overlap-summary.json")
    assert audit["complete"], "2B overlap audit must finish first"
    screened_path = DATA / "screened-records.jsonl"
    assert sha(screened_path) == audit["screened_records_sha256"]
    records = rows(screened_path)

    # Load all completed models (3 reused + all completed new models)
    scores = {}
    meta = {}
    for mid, info in manifest["reused_models"].items():
        p = ROOT / info["reuse_dir"]
        c = read(p / "complete.json")
        assert c["complete"] and c["parameters_unchanged"] and c["native_checkpoint_files_unchanged"]
        f = p / "query-scores.jsonl"
        assert sha(f) == c["query_scores_sha256"]
        scores[mid] = {r["query_id"]: r for r in rows(f)}
        meta[mid] = {
            "width": info["width"],
            "parameters": info["parameters"],
            "schedule": info["schedule"],
            "nominal_tokens": info["nominal_tokens"],
            "actual_targets": info["actual_targets"],
            "reused": True,
        }

    for mid, info in manifest["models"].items():
        p = OUT / mid
        if not (p / "complete.json").exists():
            continue
        c = read(p / "complete.json")
        assert c["complete"] and c["parameters_unchanged"] and c["native_checkpoint_files_unchanged"]
        assert c["manifest_sha256"] == mh
        f = p / "query-scores.jsonl"
        assert sha(f) == c["query_scores_sha256"]
        scores[mid] = {r["query_id"]: r for r in rows(f)}
        meta[mid] = {
            "width": info["width"],
            "parameters": info["parameters"],
            "schedule": info["schedule"],
            "nominal_tokens": info["nominal_tokens"],
            "actual_targets": info["actual_targets"],
            "reused": False,
        }

    ordered_ids = sorted(scores.keys(), key=lambda m: (meta[m]["width"], meta[m]["nominal_tokens"]))
    rng = np.random.default_rng(6220)
    summary = []
    for dataset in sorted(set(r["dataset"] for r in records)):
        for subset in ["clean_2b", "all"]:
            rr = [r for r in records if r["dataset"] == dataset and (subset == "all" or r["clean_primary"])]
            y = np.array([r["target"] for r in rr])
            q = [hashlib.sha256(r["sequence"].encode()).hexdigest() for r in rr]
            x = {m: np.array([scores[m][h]["mean_log_likelihood"] for h in q]) for m in ordered_ids}
            rho = {m: corr(v, y) for m, v in x.items()}
            pg, pi = np.unique([r["promoter_group"] for r in rr], return_inverse=True)
            rg, ri = np.unique([r.get("rbs_group") or "" for r in rr], return_inverse=True)
            boot = {m: [] for m in ordered_ids}
            for _ in range(2000):
                w = np.bincount(rng.integers(len(pg), size=len(pg)), minlength=len(pg))[pi]
                if dataset == "kosuri_protein":
                    w = w * np.bincount(rng.integers(len(rg), size=len(rg)), minlength=len(rg))[ri]
                ix = np.repeat(np.arange(len(rr)), w)
                for m in ordered_ids:
                    boot[m].append(corr(x[m][ix], y[ix]))
            summary.append(
                {
                    "dataset": dataset,
                    "subset": subset,
                    "n": len(rr),
                    "spearman": rho,
                    "ci95": {m: interval(boot[m]) for m in ordered_ids},
                    "GC_spearman": corr([(r["sequence"].count("G") + r["sequence"].count("C")) / len(r["sequence"]) for r in rr], y),
                }
            )

    out_doc = {
        "study": STUDY,
        "manifest_sha256": mh,
        "n_models_scored": len(ordered_ids),
        "n_models_total_planned": len(manifest["reused_models"]) + len(manifest["models"]),
        "models": {m: meta[m] for m in ordered_ids},
        "overlap_2b_counts": audit["counts"],
        "metrics": summary,
    }
    (OUT / "summary.json").write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n")

    # Build clean Markdown table (clean_2b subset)
    primary = [r for r in summary if r["subset"] == "clean_2b"]
    datasets = [r["dataset"] for r in primary]
    lines = [
        f"# Expanded Zero-Shot Regulatory Benchmarks (`{STUDY}`)",
        "",
        f"Models scored: **{len(ordered_ids)} / {out_doc['n_models_total_planned']}** (2B-stream overlap-screened clean subset).",
        "",
        "| Model | Params | Tokens | Sched | " + " | ".join(datasets) + " |",
        "|---|---:|---:|---|" + "|".join(["---:"] * len(datasets)) + "|",
    ]
    by_ds = {r["dataset"]: r for r in primary}
    for m in ordered_ids:
        mm = meta[m]
        tok_s = f"{mm['nominal_tokens']//1_000_000}M" if mm["nominal_tokens"] < 1_000_000_000 else f"{mm['nominal_tokens']//1_000_000_000}B"
        vals = [f"{by_ds[ds]['spearman'][m]:+.4f}" for ds in datasets]
        lines.append(f"| `{m}` | {mm['parameters']/1e6:.1f}M | {tok_s} | {mm['schedule']} | " + " | ".join(vals) + " |")
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

    # Two-panel summary plot: (A) Kosuri & promoters vs N at 1B/2B, (B) vs D for w512 & w1024
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ds_colors = {
        "kosuri_protein": "#c0392b",
        "lafleur3a": "#2980b9",
        "urtecho3c": "#27ae60",
        "hossain3d": "#8e44ad",
        "yuS3": "#e67e22",
    }
    ax = axes[0]
    m1b = [m for m in ordered_ids if meta[m]["nominal_tokens"] == 1_000_000_000]
    if m1b:
        xs = [meta[m]["parameters"] / 1e6 for m in m1b]
        for ds in datasets:
            ys = [by_ds[ds]["spearman"][m] for m in m1b]
            ax.plot(xs, ys, "-o", color=ds_colors.get(ds, "#333"), lw=2, ms=5.5, label=ds)
        ax.set_xscale("log")
        ax.axhline(0, color="gray", ls="--", lw=0.9)
        ax.set_xlabel("Parameters N (millions)")
        ax.set_ylabel("Zero-shot Spearman rho (clean 2B subset)")
        ax.set_title("A. Size scaling at 1B tokens")
        ax.grid(alpha=0.22)
        ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    for w, ls, mk in [(512, "--", "s"), (1024, "-", "o")]:
        mw = [m for m in ordered_ids if meta[m]["width"] == w]
        if not mw:
            continue
        xs = [meta[m]["nominal_tokens"] / 1e6 for m in mw]
        ys = [by_ds["kosuri_protein"]["spearman"][m] for m in mw]
        ax.plot(xs, ys, ls, marker=mk, lw=2, ms=6, label=f"Kosuri w{w}")
    ax.set_xscale("log")
    ax.axhline(0, color="gray", ls="--", lw=0.9)
    ax.set_xlabel("Training tokens D (millions)")
    ax.set_ylabel("Zero-shot Spearman rho (Kosuri protein)")
    ax.set_title("B. Kosuri expression vs. training tokens")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT / "scaling-regulatory.png", dpi=170)
    plt.close(fig)
    print("REPORT_COMPLETE", len(ordered_ids), "models ->", OUT / "RESULTS.md")


if __name__ == "__main__":
    main()
