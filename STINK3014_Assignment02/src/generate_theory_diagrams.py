"""
Generate crisp academic architecture diagrams for Part I (Theoretical Concepts):
- SOM Architecture & Neighbourhood Function
- ART F1/F2 Resonance & Vigilance Control Flow
- Autoencoder Encoder-Bottleneck-Decoder Architecture
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from src.data_preprocessing import FIGURES_DIR, ensure_directories


def draw_box(ax, x, y, w, h, text, fc="#F8FAFC", ec="#1E293B", fontsize=9.5, fontweight="bold", text_color="#0F172A"):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc, edgecolor=ec, linewidth=1.4
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=text_color)


def generate_som_diagram(out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.25, 1]})

    # Left: Input layer -> 2D Kohonen grid with BMU & neighbourhood
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_title("(a) SOM Competitive Architecture (8D Input → 2D Lattice)", fontsize=11, fontweight="bold")

    # Input vector nodes
    in_y = np.linspace(1.0, 5.4, 5)
    labels_in = [r"$x_1$ (Age)", r"$x_2$ (BMI)", r"$\vdots$", r"$x_7$ (Sleep)", r"$x_8$ (Diet)"]
    for y, lbl in zip(in_y, labels_in):
        circ = patches.Circle((1.3, y), 0.36, facecolor="#E0F2FE", edgecolor="#0284C7", linewidth=1.3)
        ax.add_patch(circ)
        ax.text(1.3, y, lbl, ha="center", va="center", fontsize=8, fontweight="bold", color="#0C4A6E")

    ax.text(1.3, 6.05, "Input Layer\n(x ∈ ℝ⁸)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F172A")

    # 2D SOM grid (5x5 visual schematic)
    gx = np.linspace(5.0, 9.0, 5)
    gy = np.linspace(1.1, 5.1, 5)
    bmu = (2, 2)
    for i, x in enumerate(gx):
        for j, y in enumerate(gy):
            dist = np.hypot(i - bmu[0], j - bmu[1])
            if (i, j) == bmu:
                fc, ec = "#DC2626", "#7F1D1D"
            elif dist <= 1.45:
                fc, ec = "#FCA5A5", "#B91C1C"
            elif dist <= 2.25:
                fc, ec = "#FEF3C7", "#D97706"
            else:
                fc, ec = "#F1F5F9", "#475569"
            node = patches.Circle((x, y), 0.27, facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=3)
            ax.add_patch(node)
            if (i, j) == bmu:
                ax.text(x, y, "BMU", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", zorder=4)

    # Grid lines
    for x in gx:
        ax.plot([x, x], [gy[0], gy[-1]], color="#CBD5E1", lw=0.8, zorder=1)
    for y in gy:
        ax.plot([gx[0], gx[-1]], [y, y], color="#CBD5E1", lw=0.8, zorder=1)

    # Connections from input to BMU
    for y in [in_y[0], in_y[1], in_y[3], in_y[4]]:
        ax.annotate("", xy=(gx[bmu[0]] - 0.3, gy[bmu[1]]), xytext=(1.68, y),
                    arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 0.9, "alpha": 0.75})

    ax.text(3.35, 4.45, r"Weights $\mathbf{w}_i \in \mathbb{R}^8$", ha="center", fontsize=8.8,
            fontweight="bold", color="#334155", bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#CBD5E1"})
    ax.text(7.0, 6.05, "2D Kohonen Competitive Layer\n(BMU + Decaying Neighbourhood)", ha="center",
            va="center", fontsize=9.5, fontweight="bold", color="#0F172A")

    # Right: Gaussian Neighbourhood Decay
    ax2 = axes[1]
    d = np.linspace(-4, 4, 300)
    for sigma, col, lbl in [(2.0, "#0F766E", r"Early training ($\sigma = 2.0$)"),
                            (1.0, "#2563EB", r"Mid training ($\sigma = 1.0$)"),
                            (0.45, "#DC2626", r"Fine-tuning ($\sigma = 0.45$)")]:
        h = np.exp(-(d ** 2) / (2 * sigma ** 2))
        ax2.plot(d, h, color=col, linewidth=2.2, label=lbl)
    ax2.set_title("(b) Gaussian Neighbourhood Function $h_{bi}(t)$", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Lattice Distance from BMU ($\\|r_b - r_i\\|$)")
    ax2.set_ylabel("Neighbourhood Weight $h_{bi}(t)$")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(fontsize=8.5, frameon=True)

    plt.tight_layout()
    out = out_dir / "fig00_theory_som_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_art_diagram(out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(6.0, 5.85, "Adaptive Resonance Theory (ART) Two-Layer Architecture & Vigilance Loop",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color="#0F172A")

    # Input I
    draw_box(ax, 0.4, 2.35, 1.8, 1.2, "Input Pattern\nI (x)", fc="#E0F2FE", ec="#0284C7")
    # F1 Layer
    draw_box(ax, 3.0, 2.1, 2.4, 1.7, "F1 Layer\n(Input / Comparison)\nComputes match:\nI ∩ w_j", fc="#ECFDF5", ec="#059669")
    # F2 Layer
    draw_box(ax, 6.8, 2.1, 2.4, 1.7, "F2 Layer\n(Category / Recognition)\nWinner-Take-All (WTA)\nChoice T_j", fc="#EEF2FF", ec="#4F46E5")
    # Orienting Subsystem / Vigilance
    draw_box(ax, 3.0, 0.25, 6.2, 1.15,
             "Orienting Subsystem (Vigilance Test)\nCompare Match Ratio ||I ∩ w_j|| / ||I||  ≥  ρ (Vigilance Parameter)",
             fc="#FEF3C7", ec="#D97706")
    # Outcomes
    draw_box(ax, 9.75, 3.6, 1.95, 1.3, "RESONANCE\n(Match ≥ ρ)\nUpdate weights\nfor category j*", fc="#DCFCE7", ec="#16A34A", fontsize=8.5)
    draw_box(ax, 9.75, 1.1, 1.95, 1.5, "RESET\n(Match < ρ)\nInhibit j*, search\nnext F2 node or\nallocate new node", fc="#FEE2E2", ec="#DC2626", fontsize=8.3)

    # Arrows
    ax.annotate("", xy=(3.0, 2.95), xytext=(2.2, 2.95), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#0F172A"})
    ax.annotate("", xy=(6.8, 3.35), xytext=(5.4, 3.35), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#0284C7"})
    ax.text(6.1, 3.68, "Bottom-Up\nWeights (b_ij)", ha="center", fontsize=8, color="#0369A1", fontweight="bold")

    ax.annotate("", xy=(5.4, 2.55), xytext=(6.8, 2.55), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#4F46E5"})
    ax.text(6.1, 2.15, "Top-Down\nExpectation (t_ji)", ha="center", fontsize=8, color="#3730A3", fontweight="bold")

    ax.annotate("", xy=(4.2, 1.4), xytext=(4.2, 2.1), arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#B45309"})
    ax.annotate("", xy=(8.0, 2.1), xytext=(8.0, 1.4), arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#DC2626", "ls": "--"})
    ax.text(8.55, 1.72, "Reset Signal", ha="center", fontsize=7.8, color="#B91C1C", fontweight="bold")

    ax.annotate("", xy=(9.75, 4.25), xytext=(9.2, 3.45), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#16A34A"})
    ax.annotate("", xy=(9.75, 1.85), xytext=(9.2, 2.35), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#DC2626"})

    plt.tight_layout()
    out = out_dir / "fig00_theory_art_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_autoencoder_diagram(out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(6.0, 4.85, "Undercomplete Autoencoder Architecture & Reconstruction-Based Anomaly Detection",
            ha="center", va="center", fontsize=11.8, fontweight="bold", color="#0F172A")

    layers = [
        (1.2, 5, "#E0F2FE", "#0284C7", "Input\n$\\mathbf{x} \\in \\mathbb{R}^d$"),
        (3.2, 4, "#DBEAFE", "#2563EB", "Encoder\nHidden"),
        (5.2, 2, "#FEF3C7", "#D97706", "Bottleneck\n$\\mathbf{z} = f_\\theta(\\mathbf{x})$\n$(k < d)$"),
        (7.2, 4, "#EDE9FE", "#7C3AED", "Decoder\nHidden"),
        (9.2, 5, "#DCFCE7", "#16A34A", "Output\n$\\hat{\\mathbf{x}} = g_\\phi(\\mathbf{z})$"),
    ]

    coords = []
    for lx, n_nodes, fc, ec, title in layers:
        ys = np.linspace(2.6 - 0.36 * (n_nodes - 1), 2.6 + 0.36 * (n_nodes - 1), n_nodes)
        coords.append([(lx, y) for y in ys])
        ax.text(lx, 0.55, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")

    # Draw edges
    for l_idx in range(len(coords) - 1):
        for (x1, y1) in coords[l_idx]:
            for (x2, y2) in coords[l_idx + 1]:
                ax.plot([x1, x2], [y1, y2], color="#CBD5E1", lw=0.8, zorder=1)

    # Draw nodes
    for (lx, n_nodes, fc, ec, _), pts in zip(layers, coords):
        for (x, y) in pts:
            ax.add_patch(patches.Circle((x, y), 0.24, facecolor=fc, edgecolor=ec, lw=1.4, zorder=3))

    # Encoder / Decoder brackets
    ax.text(3.2, 4.25, "Encoder $f_\\theta$", ha="center", fontsize=9.5, fontweight="bold", color="#1D4ED8")
    ax.text(7.2, 4.25, "Decoder $g_\\phi$", ha="center", fontsize=9.5, fontweight="bold", color="#6D28D9")

    # Loss box
    draw_box(ax, 10.05, 1.5, 1.75, 2.2,
             "MSE Loss\n$L(\\mathbf{x},\\hat{\\mathbf{x}})$\n\nNormal:\n$L \\leq \\tau$\nAnomaly:\n$L > \\tau$",
             fc="#FEE2E2", ec="#DC2626", fontsize=8.3)
    ax.annotate("", xy=(10.05, 2.6), xytext=(9.48, 2.6), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#DC2626"})

    plt.tight_layout()
    out = out_dir / "fig00_theory_autoencoder_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_theory_diagrams() -> None:
    ensure_directories()
    p1 = generate_som_diagram(FIGURES_DIR)
    p2 = generate_art_diagram(FIGURES_DIR)
    p3 = generate_autoencoder_diagram(FIGURES_DIR)
    print(f"Generated theory diagrams:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    generate_all_theory_diagrams()
