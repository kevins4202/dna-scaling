"""Generate a clean 250-DPI 12L StripedHyena-2 architecture diagram highlighting ONLY the 2 differences from a standard Transformer."""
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


def box(ax, x, y, w, h, text, fc, ec="#555555", tc="#111111", fs=8.2, bold=False, lw=1.0):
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
        arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.15, shrinkA=0, shrinkB=0),
    )


def main():
    fig, ax = plt.subplots(figsize=(8.0, 5.1))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    ax.text(5.4, 6.72, "12L StripedHyena-2 vs. Standard Transformer",
            ha="center", va="center", fontsize=12.4, fontweight="bold", color="#111111")

    # Compact 3-pill legend right under title: Gray = Standard Transformer, Blue = Swap 1, Green = Swap 2
    box(ax, 0.70, 6.18, 2.75, 0.32, "Standard Transformer (same)", "#efefef", ec="#888888", tc="#444444", fs=7.7)
    box(ax, 3.65, 6.18, 3.25, 0.32, "Diff 1: Hyena Conv replaces Attn", "#b8daf0", ec="#1f6fa8", tc="#0b3a5c", fs=7.7, bold=True, lw=1.2)
    box(ax, 7.10, 6.18, 3.00, 0.32, "Diff 2: 7-bp Conv inside MLP", "#cdecd0", ec="#267a34", tc="#12471b", fs=7.7, bold=True, lw=1.2)

    # Left column: Full 12-layer stack
    lx, lw_box = 0.35, 4.15
    lcx = lx + lw_box / 2
    ax.text(lcx, 5.82, "12-Layer Stack (4,096 bp)", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color="#222222")

    # Standard Transformer input/output in neutral gray
    box(ax, lx, 0.22, lw_box, 0.40, "DNA Input (A/C/G/T) → Token Emb", "#efefef", ec="#888888", tc="#444444", fs=7.8)
    arrow(ax, lcx, 0.64, lcx, 0.86)

    # 11 Hyena layers highlighted in shades of blue; L12 FlashAttention-2 in neutral gray (same as Transformer!)
    layers = [
        ("L1   Hyena-SE  (short conv, 7 bp)", "#d9eef9", "#1f6fa8", "#0b3a5c", True),
        ("L2   Hyena-MR  (medium conv, 128 bp)", "#b8daf0", "#1f6fa8", "#0b3a5c", True),
        ("L3   Hyena-LI  (long modal, 4,096 bp)", "#8ec3e6", "#1f6fa8", "#0b3a5c", True),
        ("L4   Hyena-LI  (long modal, 4,096 bp)", "#8ec3e6", "#1f6fa8", "#0b3a5c", True),
        ("L5   Hyena-SE  (short conv, 7 bp)", "#d9eef9", "#1f6fa8", "#0b3a5c", True),
        ("L6   Hyena-MR  (medium conv, 128 bp)", "#b8daf0", "#1f6fa8", "#0b3a5c", True),
        ("L7   Hyena-LI  (long modal, 4,096 bp)", "#8ec3e6", "#1f6fa8", "#0b3a5c", True),
        ("L8   Hyena-SE  (short conv, 7 bp)", "#d9eef9", "#1f6fa8", "#0b3a5c", True),
        ("L9   Hyena-MR  (medium conv, 128 bp)", "#b8daf0", "#1f6fa8", "#0b3a5c", True),
        ("L10  Hyena-LI  (long modal, 4,096 bp)", "#8ec3e6", "#1f6fa8", "#0b3a5c", True),
        ("L11  Hyena-LI  (long modal, 4,096 bp)", "#8ec3e6", "#1f6fa8", "#0b3a5c", True),
        ("L12  FlashAttention-2  (standard RoPE)", "#efefef", "#888888", "#444444", False),
    ]
    y0 = 0.88
    lh = 0.29
    gap = 0.036
    for i, (lbl, fc, ec, tc, is_diff) in enumerate(layers):
        yy = y0 + i * (lh + gap)
        box(ax, lx, yy, lw_box, lh, lbl, fc, ec=ec, tc=tc, fs=7.7, bold=is_diff, lw=1.15 if is_diff else 0.95)

    top_layer_y = y0 + 11 * (lh + gap) + lh
    arrow(ax, lcx, top_layer_y + 0.02, lcx, top_layer_y + 0.24)
    box(ax, lx, top_layer_y + 0.26, lw_box, 0.40, "RMSNorm → Tied Readout", "#efefef", ec="#888888", tc="#444444", fs=7.8)

    # Dashed zoom lines from L7 to Right column
    rx, rw_box = 5.65, 4.80
    rcx = rx + rw_box / 2
    l7_y = y0 + 6 * (lh + gap)
    ax.plot([lx + lw_box + 0.02, rx - 0.04], [l7_y + lh, 5.42], "--", color="#888888", lw=0.95)
    ax.plot([lx + lw_box + 0.02, rx - 0.04], [l7_y, 1.48], "--", color="#888888", lw=0.95)

    # Right column: Inside One Pre-Norm Block (standard parts gray, ONLY the 2 swaps colored!)
    outer = FancyBboxPatch(
        (rx, 1.48), rw_box, 3.94,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="#fafafa", edgecolor="#888888", linewidth=1.1,
    )
    ax.add_patch(outer)
    ax.text(rcx, 5.82, "Inside Each Layer (Pre-Norm Block)",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#222222")

    bx, bw = 6.38, 3.65
    bcx = bx + bw / 2
    box(ax, bx, 1.66, bw, 0.36, "RMSNorm", "#efefef", ec="#888888", tc="#555555", fs=8.1)
    arrow(ax, bcx, 2.04, bcx, 2.22)
    box(ax, bx, 2.24, bw, 0.58,
        "Diff 1: Hyena Gated Conv (11/12 layers)\nReplaces O(T²) Attn with O(T log T) Conv",
        "#b8daf0", ec="#1f6fa8", tc="#0b3a5c", fs=7.5, bold=True, lw=1.4)
    arrow(ax, bcx, 2.84, bcx, 3.02)
    box(ax, bcx - 0.68, 3.04, 1.36, 0.28, "+ Residual", "#efefef", ec="#888888", tc="#555555", fs=7.8)
    arrow(ax, bcx, 3.34, bcx, 3.52)
    box(ax, bx, 3.54, bw, 0.36, "RMSNorm", "#efefef", ec="#888888", tc="#555555", fs=8.1)
    arrow(ax, bcx, 3.92, bcx, 4.10)
    box(ax, bx, 4.12, bw, 0.58,
        "Diff 2: Short-Hyena MLP\nAdds 7-bp Gated Conv inside Feed-Forward",
        "#cdecd0", ec="#267a34", tc="#12471b", fs=7.6, bold=True, lw=1.4)
    arrow(ax, bcx, 4.72, bcx, 4.90)
    box(ax, bcx - 0.68, 4.92, 1.36, 0.28, "+ Residual", "#efefef", ec="#888888", tc="#555555", fs=7.8)

    # Residual skip arrows
    ax.annotate("", xy=(bcx - 0.70, 3.18), xytext=(6.00, 1.62),
                arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.0,
                                connectionstyle="angle,angleA=90,angleB=180,rad=5"))
    ax.annotate("", xy=(bcx - 0.70, 5.06), xytext=(6.00, 3.18),
                arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.0,
                                connectionstyle="angle,angleA=90,angleB=180,rad=5"))

    # Bottom right summary strip
    box(ax, rx, 0.22, rw_box, 0.96,
        "Why these 2 swaps for DNA:\n"
        "• Single-letter DNA needs long context without O(T²) cost\n"
        "• 7-bp MLP conv mixes neighboring bases (3-bp codons)",
        "#f7f7f7", ec="#999999", tc="#222222", fs=7.8)

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
