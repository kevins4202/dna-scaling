"""Generate an ultra-minimal bare-bones 250-DPI single-block diagram of StripedHyena-2 vs. standard Transformer."""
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


def box(ax, x, y, w, h, text, fc, ec="#555555", tc="#111111", fs=9.2, bold=False, lw=1.1):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.07",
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
        arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.3, shrinkA=0, shrinkB=0),
    )


def main():
    fig, ax = plt.subplots(figsize=(5.0, 4.7))
    ax.set_xlim(0, 5.4)
    ax.set_ylim(0, 5.05)
    ax.axis("off")

    outer = FancyBboxPatch(
        (0.18, 0.34), 5.04, 4.26,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#fafafa", edgecolor="#888888", linewidth=1.2,
    )
    ax.add_patch(outer)

    bx, bw = 1.00, 3.90
    bcx = bx + bw / 2

    # Input arrow into block (branches at y = 0.48)
    arrow(ax, bcx, 0.04, bcx, 0.68)

    box(ax, bx, 0.70, bw, 0.36, "RMSNorm", "#efefef", ec="#888888", tc="#555555", fs=9.0)
    arrow(ax, bcx, 1.08, bcx, 1.24)

    box(ax, bx, 1.26, bw, 0.62,
        "Hyena Gated Conv  (11/12 layers)\nreplaces Attention  [L12: FlashAttention-2]",
        "#b8daf0", ec="#1f6fa8", tc="#0b3a5c", fs=8.3, bold=True, lw=1.5)
    arrow(ax, bcx, 1.90, bcx, 2.06)

    box(ax, bcx - 0.72, 2.08, 1.44, 0.30, "+ Residual", "#efefef", ec="#888888", tc="#555555", fs=8.6)
    arrow(ax, bcx, 2.40, bcx, 2.66)

    box(ax, bx, 2.68, bw, 0.36, "RMSNorm", "#efefef", ec="#888888", tc="#555555", fs=9.0)
    arrow(ax, bcx, 3.06, bcx, 3.22)

    box(ax, bx, 3.24, bw, 0.62,
        "Short-Hyena MLP\nadds 7-bp Gated Conv inside FFN",
        "#cdecd0", ec="#267a34", tc="#12471b", fs=8.3, bold=True, lw=1.5)
    arrow(ax, bcx, 3.88, bcx, 4.04)

    box(ax, bcx - 0.72, 4.06, 1.44, 0.30, "+ Residual", "#efefef", ec="#888888", tc="#555555", fs=8.6)

    # Output arrow out of block
    arrow(ax, bcx, 4.38, bcx, 4.95)

    # Residual skip 1: branches cleanly from input trunk at y=0.50 -> left rail x=0.56 -> + Residual
    ax.plot([bcx, 0.56], [0.50, 0.50], color="#666666", lw=1.2)
    ax.annotate("", xy=(bcx - 0.74, 2.23), xytext=(0.56, 0.50),
                arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.2,
                                connectionstyle="angle,angleA=90,angleB=180,rad=6"))

    # Residual skip 2: branches cleanly from mid trunk at y=2.52 -> left rail x=0.56 -> + Residual
    ax.plot([bcx, 0.56], [2.52, 2.52], color="#666666", lw=1.2)
    ax.annotate("", xy=(bcx - 0.74, 4.21), xytext=(0.56, 2.52),
                arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.2,
                                connectionstyle="angle,angleA=90,angleB=180,rad=6"))

    fig.tight_layout(pad=0.1)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
