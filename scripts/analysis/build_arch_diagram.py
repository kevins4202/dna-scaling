"""Generate a clean, bare-bones 250-DPI architecture diagram of our 12L StripedHyena-2 model."""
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


def box(ax, x, y, w, h, text, fc, ec="#222222", tc="#111111", fs=8.4, bold=False, lw=1.1):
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
        arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.2, shrinkA=0, shrinkB=0),
    )


def main():
    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    ax.text(5.3, 6.32, "12-Layer StripedHyena-2 Architecture (4,096 bp Context)",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#111111")

    # Left column: Full 12-layer stack
    lx, lw_box = 0.35, 4.10
    lcx = lx + lw_box / 2
    ax.text(lcx, 5.86, "12-Layer Operator Schedule", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color="#222222")

    # Input -> Embedding
    box(ax, lx, 0.22, lw_box, 0.42, "DNA Input (A/C/G/T, 4,096 bp) → Token Emb", "#f2f2f2", fs=7.8)
    arrow(ax, lcx, 0.66, lcx, 0.88)

    layers = [
        ("L1   Hyena-SE  (short conv, 7 bp)", "#cfe8f3"),
        ("L2   Hyena-MR  (medium conv, 128 bp)", "#9ecae1"),
        ("L3   Hyena-LI  (long modal, 4,096 bp)", "#6baed6"),
        ("L4   Hyena-LI  (long modal, 4,096 bp)", "#6baed6"),
        ("L5   Hyena-SE  (short conv, 7 bp)", "#cfe8f3"),
        ("L6   Hyena-MR  (medium conv, 128 bp)", "#9ecae1"),
        ("L7   Hyena-LI  (long modal, 4,096 bp)", "#6baed6"),
        ("L8   Hyena-SE  (short conv, 7 bp)", "#cfe8f3"),
        ("L9   Hyena-MR  (medium conv, 128 bp)", "#9ecae1"),
        ("L10  Hyena-LI  (long modal, 4,096 bp)", "#6baed6"),
        ("L11  Hyena-LI  (long modal, 4,096 bp)", "#6baed6"),
        ("L12  FlashAttention-2  (RoPE, global)", "#fdae6b"),
    ]
    y0 = 0.90
    lh = 0.29
    gap = 0.036
    for i, (lbl, col) in enumerate(layers):
        yy = y0 + i * (lh + gap)
        box(ax, lx, yy, lw_box, lh, lbl, col, fs=7.8, bold=(i == 11), lw=1.0 if i < 11 else 1.3)

    top_layer_y = y0 + 11 * (lh + gap) + lh
    arrow(ax, lcx, top_layer_y + 0.02, lcx, top_layer_y + 0.24)
    box(ax, lx, top_layer_y + 0.26, lw_box, 0.42, "RMSNorm → Tied Readout (Next-Base Loss)", "#f2f2f2", fs=7.8)

    # Dashed zoom lines from L7 to Right column
    rx, rw_box = 5.55, 4.70
    rcx = rx + rw_box / 2
    l7_y = y0 + 6 * (lh + gap)
    ax.plot([lx + lw_box + 0.02, rx - 0.04], [l7_y + lh, 5.42], "--", color="#777777", lw=0.95)
    ax.plot([lx + lw_box + 0.02, rx - 0.04], [l7_y, 1.48], "--", color="#777777", lw=0.95)

    # Right column: Inside One ParallelBlock
    outer = FancyBboxPatch(
        (rx, 1.48), rw_box, 3.94,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="#fafafa", edgecolor="#555555", linewidth=1.2,
    )
    ax.add_patch(outer)
    ax.text(rcx, 5.86, "Inside Each Layer (Pre-Norm Block)",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#222222")

    bx, bw = 6.30, 3.50
    bcx = bx + bw / 2
    box(ax, bx, 1.68, bw, 0.38, "RMSNorm", "#e8e8e8", fs=8.3)
    arrow(ax, bcx, 2.08, bcx, 2.26)
    box(ax, bx, 2.28, bw, 0.54, "Sequence Mixer\n(Hyena-SE / MR / LI  or  Attention)", "#b7d8eb", fs=8.0, bold=True)
    arrow(ax, bcx, 2.84, bcx, 3.02)
    box(ax, bcx - 0.68, 3.04, 1.36, 0.30, "+ Residual", "#ffffff", fs=8.0, bold=True)
    arrow(ax, bcx, 3.36, bcx, 3.54)
    box(ax, bx, 3.56, bw, 0.38, "RMSNorm", "#e8e8e8", fs=8.3)
    arrow(ax, bcx, 3.96, bcx, 4.14)
    box(ax, bx, 4.16, bw, 0.54, "Short-Hyena MLP\n(Proj + 7-bp Gated Conv + Out)", "#d9f0d3", fs=8.0, bold=True)
    arrow(ax, bcx, 4.72, bcx, 4.90)
    box(ax, bcx - 0.68, 4.92, 1.36, 0.30, "+ Residual", "#ffffff", fs=8.0, bold=True)

    # Residual skip arrows cleanly routed on the left rail (x = 5.90)
    ax.annotate("", xy=(bcx - 0.70, 3.19), xytext=(5.90, 1.62),
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.05,
                                connectionstyle="angle,angleA=90,angleB=180,rad=5"))
    ax.annotate("", xy=(bcx - 0.70, 5.07), xytext=(5.90, 3.19),
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.05,
                                connectionstyle="angle,angleA=90,angleB=180,rad=5"))

    # Compact Transformer contrast box at bottom right
    box(ax, rx, 0.22, rw_box, 0.96,
        "vs. Standard Transformer:\n"
        "• 11 sub-quadratic Hyena conv layers + 1 Attention layer\n"
        "• Width d scaled 224 → 1024 (5.2M → 102.5M params)",
        "#fff7ec", ec="#cc8400", fs=7.7)

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
