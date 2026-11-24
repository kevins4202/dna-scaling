"""Aggregate completed bio-bench-suite-v1 results into summary.json, RESULTS.md, and scaling plots."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
STUDY = "bio-bench-suite-v1"
OUT = ROOT / "reports" / STUDY


def read(p: Path):
    return json.loads(p.read_text())


def main() -> None:
    manifest = read(OUT / "models.json")
    rows = []
    nat_ref = None
    for mid, item in manifest["models"].items():
        comp_p = OUT / mid / "complete.json"
        if not comp_p.exists():
            continue
        comp = read(comp_p)
        b2 = read(OUT / mid / "coding-mutations.json")
        b3 = read(OUT / mid / "periodicity.json")
        b4a = read(OUT / mid / "gtdb-test-nll.json")
        b4b = read(OUT / mid / "generation-structure.json")
        if nat_ref is None:
            nat_ref = b4b["natural_reference"]
        rows.append(
            {
                "model_id": mid,
                "width": item["width"],
                "parameters": item["parameters"],
                "nominal_tokens": item["nominal_tokens"],
                "actual_targets": item["actual_targets"],
                "schedule": item["schedule"],
                "slices": item["slices"],
                "summary": comp["summary"],
                "b2": b2,
                "b3": b3,
                "b4a": b4a,
                "b4b": b4b,
            }
        )

    assert rows, "No completed bio-bench-suite-v1 models found"
    (OUT / "summary.json").write_text(json.dumps({"study": STUDY, "natural_reference": nat_ref, "models": rows}, indent=2) + "\n")

    col_a = sorted([r for r in rows if "col_a_1b" in r["slices"]], key=lambda x: x["parameters"])
    row_1024 = sorted([r for r in rows if "row_w1024" in r["slices"]], key=lambda x: x["nominal_tokens"])

    def fmt_table(subset, label):
        lines = [
            f"### {label}",
            "| Model | Params | Budget | Test NLL | Syn3 vs Mis3 AUROC | Syn3 vs Stop AUROC | 3bp vs 1bp FS AUROC | Wobble Excess | P3 AC Excess | P3 FFT SNR | Gen Longest ORF (bp) | Gen 6-mer JSD | Gen GC r |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in subset:
            s = r["summary"]
            lines.append(
                f"| `{r['model_id']}` | {r['parameters']/1e6:.1f}M | {r['nominal_tokens']/1e6:.0f}M | "
                f"{s['b4a/gtdb_test_ordinary_nll']:.4f} | {s['b2/auroc_syn3_vs_mis3']:.3f} | "
                f"{s['b2/auroc_syn3_vs_nonsense']:.3f} | {s['b2/auroc_inframe3_vs_fs1_post_orf']:.3f} | "
                f"{s['b3/wobble_excess_nll']:.4f} | {s['b3/p3_excess_autocorr']:.4f} | "
                f"{s['b3/p3_fft_snr_mean']:.2f} | {s['b4b/gen_longest_orf_bp']:.1f} | "
                f"{s['b4b/gen_kmer6_jsd']:.4f} | {s['b4b/gen_gc_corr']:.3f} |"
            )
        return "\n".join(lines)

    md = [
        f"# Biological Benchmark Suite (`{STUDY}`)",
        "",
        f"Completed checkpoints: **{len(rows)} / {len(manifest['models'])}**.",
        "",
        fmt_table(col_a, "Column A — Model Size Scaling at Fixed 1B Tokens"),
        "",
        fmt_table(row_1024, "Last Row — Token Budget Scaling on Flagship `w1024` (102.5M)"),
        "",
    ]
    if nat_ref:
        md.append(
            f"**Natural GTDB reference (64 matched 1,024-bp continuations):** "
            f"longest ORF = `{nat_ref['longest_orf_bp_mean']:.1f}` bp, "
            f"frame stop asymmetry = `{nat_ref['frame_stop_asymmetry']:.4f}`, "
            f"GC $r$ = `{nat_ref['gc_corr_with_prompt']:.3f}`, "
            f"zlib ratio = `{nat_ref['zlib_compression_ratio']:.3f}`."
        )
    (OUT / "RESULTS.md").write_text("\n".join(md) + "\n")

    # 2x4 scaling figure: top row = Col A (size @ 1B), bottom row = Last Row (w1024 @ 50M..2B)
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.8), dpi=160)
    for row_idx, (subset, x_key, x_scale, x_label, title_prefix) in enumerate([
        (col_a, "parameters", 1e6, "Parameters (M)", "Size @ 1B"),
        (row_1024, "nominal_tokens", 1e6, "Training Tokens (M)", "w1024 (103M)"),
    ]):
        if not subset:
            continue
        xs = [r[x_key] / x_scale for r in subset]
        # Panel 0: Test NLL
        ax = axes[row_idx, 0]
        ax.plot(xs, [r["summary"]["b4a/gtdb_test_ordinary_nll"] for r in subset], "o-", lw=2)
        ax.set_xscale("log")
        ax.set_title(f"{title_prefix}: GTDB Test NLL")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Test NLL (nats)")
        ax.grid(alpha=0.3)

        # Panel 1: Coding AUROCs (#2)
        ax = axes[row_idx, 1]
        ax.plot(xs, [r["summary"]["b2/auroc_syn3_vs_mis3"] for r in subset], "o-", label="Syn3 vs Mis3")
        ax.plot(xs, [r["summary"]["b2/auroc_syn3_vs_nonsense"] for r in subset], "s-", label="Syn3 vs Stop")
        ax.plot(xs, [r["summary"]["b2/auroc_inframe3_vs_fs1_post_orf"] for r in subset], "^-", label="3bp vs 1bp FS")
        ax.axhline(0.5, ls="--", color="gray", lw=1)
        ax.set_xscale("log")
        ax.set_title(f"{title_prefix}: Genetic Code (#2)")
        ax.set_xlabel(x_label)
        ax.set_ylabel("AUROC")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        # Panel 2: Periodicity (#3)
        ax = axes[row_idx, 2]
        ax.plot(xs, [r["summary"]["b3/wobble_excess_nll"] for r in subset], "o-", label="Wobble NLL excess")
        ax.plot(xs, [r["summary"]["b3/p3_excess_autocorr"] for r in subset], "s-", label="P3 autocorr excess")
        ax.axhline(0.0, ls="--", color="gray", lw=1)
        ax.set_xscale("log")
        ax.set_title(f"{title_prefix}: 3-bp Periodicity (#3)")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Excess (nats / corr)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        # Panel 3: Generation structure (#4B)
        ax = axes[row_idx, 3]
        ax.plot(xs, [r["summary"]["b4b/gen_longest_orf_bp"] for r in subset], "o-", label="Gen Longest ORF (bp)")
        if nat_ref:
            ax.axhline(nat_ref["longest_orf_bp_mean"], ls="--", color="green", lw=1.2, label="Natural GTDB")
        ax.set_xscale("log")
        ax.set_title(f"{title_prefix}: Gen ORF Length (#4B)")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Mean Longest ORF (bp)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "bio-bench-scaling.png")
    print(f"Wrote {OUT / 'RESULTS.md'} and {OUT / 'bio-bench-scaling.png'}")


if __name__ == "__main__":
    main()
