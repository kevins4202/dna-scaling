"""Generate a bare-bones 250-DPI 12L StripedHyena-2 architecture diagram (no title, no why-boxes) showing exact Transformer replacements."""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "poster_and_paper/figures/col1_loss_scaling/00_stripedhyena2_arch.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.dpi": 250,
})


def box(ax, x, y, w, h, text, fc, ec="#666666", tc="#111111", fs=8.0, bold=False, lw=1.0):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs,
        fontweight="bold" if bold else "normal", color=tc,
    )


def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.2, shrinkA=0, shrinkB=0),
    )


def main():
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 5.55)
    ax.axis("off")

    # Left: Bare-bones 12-layer stack
    lx, lw_box = 0.20, 4.05
    lcx = lx + lw_box / 2

    box(ax, lx, 0.14, lw_box, 0.38, "DNA Input (A/C/G/T, 4,096 bp) → Emb", "#efefef", ec="#888888", tc="#444444", fs=7.7)
    arrow(ax, lcx, 0.54, lcx, 0.74)

    layers = [
        ("L1   Hyena-SE  (7-bp conv)", "#d9eef9", "#1f6fa8", "#0b3a5c", True),
        ("L2   Hyena-MR  (128-bp conv)", "#b8daf0", "#1f6fa8", "#0b3a5c", True),
        ("L3   Hyena-LI  (4,096-bp modal)", "#8ec3e6", "#1f6fa8", "#0b3a5c", True),
        ("L4   Hyena-LI  (4,096-bp modal)", "#8ec3e6", "#1f6fa8", "#0b3a5c", True),
        ("L5   Hyena-SE  (7-bp conv)", "#d9eef9", "#1f6fa8", "#0b3a5c", True),
        ("L6   Hyena-MR  (128-bp conv)", "#b8daf0", "#1f6fa8", "#0b3a5c", True),
        ("L7   Hyena-LI  (4,096-bp modal)", "#8ec3e6", "#1f6fa8", "#0b3a5c", True),
        ("L8   Hyena-SE  (7-bp conv)", "#d9eef9", "#1f6fa8", "#0b3a5c", True),
        ("L9   Hyena-MR  (128-bp conv)", "#b8daf0", "#1f6fa8", "#0b3a5c", True),
        ("L10  Hyena-LI  (4,096-bp modal)", "#8ec3e6", "#1f6fa8", "#0b3a5c", True),
        ("L11  Hyena-LI  (4,096-bp modal)", "#8ec3e6", "#1f6fa8", "#0b3a5c", True),
        ("L12  FlashAttention-2  (RoPE)", "#efefef", "#888888", "#444444", False),
    ]
    y0 = 0.76
    lh = 0.285
    gap = 0.036
    for i, (lbl, fc, ec, tc, is_diff) in enumerate(layers):
        yy = y0 + i * (lh + gap)
        box(ax, lx, yy, lw_box, lh, lbl, fc, ec=ec, tc=tc, fs=7.7, bold=is_diff, lw=1.15 if is_diff else 0.95)

    top_layer_y = y0 + 11 * (lh + gap) + lh
    arrow(ax, lcx, top_layer_y + 0.02, lcx, top_layer_y + 0.22)
    box(ax, lx, top_layer_y + 0.24, lw_box, 0.38, "RMSNorm → Tied Readout", "#efefef", ec="#888888", tc="#444444", fs=7.8)

    # Dashed zoom lines from L7 to Right block
    rx, rw_box = 5.20, 5.20
    l7_y = y0 + 6 * (lh + gap)
    ax.plot([lx + lw_box + 0.02, rx - 0.04], [l7_y + lh, 5.10], "--", color="#888888", lw=0.95)
    ax.plot([lx + lw_box + 0.02, rx - 0.04], [l7_y, 0.50], "--", color="#888888", lw=0.95)

    # Right: Single Pre-Norm Block (highlighting exact removals & replacements)
    outer = FancyBboxPatch(
        (rx, 0.50), rw_box, 4.60,
        boxstyle="round,pad=0.04,rounding_size=0.11",
        facecolor="#fafafa", edgecolor="#888888", linewidth=1.15,
    )
    ax.add_patch(outer)

    bx, bw = 6.00, 4.10
    bcx = bx + bw / 2

    # Input arrow into block
    arrow(ax, bcx, 0.14, bcx, 0.88)

    box(ax, bx, 0.90, bw, 0.36, "RMSNorm", "#efefef", ec="#888888", tc="#555555", fs=8.5)
    arrow(ax, bcx, 1.28, bcx, 1.46)

    box(ax, bx, 1.48, bw, 0.72,
        "Hyena Gated Conv  (L1–L11)\n"
        "− Removes: O(T²) Self-Attention\n"
        "+ Replaces with: 1D Conv + Gating",
        "#b8daf0", ec="#1f6fa8", tc="#0b3a5c", fs=7.8, bold=True, lw=1.45)
    arrow(ax, bcx, 2.22, bcx, 2.40)

    box(ax, bcx - 0.72, 2.42, 1.44, 0.30, "+ Residual", "#efefef", ec="#888888", tc="#555555", fs=8.2)
    arrow(ax, bcx, 2.74, bcx, 3.00)

    box(ax, bx, 3.02, bw, 0.36, "RMSNorm", "#efefef", ec="#888888", tc="#555555", fs=8.5)
    arrow(ax, bcx, 3.40, bcx, 3.58)

    box(ax, bx, 3.60, bw, 0.72,
        "Short-Hyena MLP  (all 12 layers)\n"
        "− Removes: 4× Pointwise FFN (GELU/SwiGLU)\n"
        "+ Replaces with: d→3d + 7-bp Gated Conv → d",
        "#cdecd0", ec="#267a34", tc="#12471b", fs=7.7, bold=True, lw=1.45)
    arrow(ax, bcx, 4.34, bcx, 4.52)

    box(ax, bcx - 0.72, 4.54, 1.44, 0.30, "+ Residual", "#efefef", ec="#888888", tc="#555555", fs=8.2)

    # Output arrow out of block
    arrow(ax, bcx, 4.86, bcx, 5.42)

    # Clean connected residual skip rails on x = 5.56
    ax.plot([bcx, 5.56], [0.68, 0.68], color="#666666", lw=1.15)
    ax.annotate("", xy=(bcx - 0.74, 2.57), xytext=(5.56, 0.68),
                arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.15,
                                connectionstyle="angle,angleA=90,angleB=180,rad=6"))

    ax.plot([bcx, 5.56], [2.86, 2.86], color="#666666", lw=1.15)
    ax.annotate("", xy=(bcx - 0.74, 4.69), xytext=(5.56, 2.86),
                arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.15,
                                connectionstyle="angle,angleA=90,angleB=180,rad=6"))

    fig.tight_layout(pad=0.1)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
