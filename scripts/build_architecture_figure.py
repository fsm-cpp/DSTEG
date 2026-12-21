"""Build Paper Fig. 1 (fig1_dsteg_architecture_vector.pdf) as native vector art.

Requires the official Case Western Reserve University (CWRU) 48 kHz Normal Baseline
recording ``100.mat`` (containing ``X100_DE_time`` and ``X100_FE_time``) to plot the
real top-panel waveforms. Never synthesizes or simulates waveforms when absent.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from scipy.io import loadmat

W, H = 515.0, 296.0
BLUE, GREEN, RED, AMBER, GRAY = "#2166AC", "#16826B", "#C45148", "#8C510A", "#677885"
INK, BORDER = "#202930", "#627785"
PALE_BLUE, PALE_GREEN, PALE_RED, PALE_GRAY = "#F0F6FB", "#F0F7F3", "#FCF3F2", "#F4F6F7"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "path.simplify": False,
    "axes.linewidth": 0.5,
})


def resolve_cwru_mat(repo_root: Path, explicit_path: Path | None) -> Path:
    candidates = []
    if explicit_path is not None:
        candidates.append(explicit_path)
    candidates.extend([
        repo_root / "data" / "raw" / "cwru" / "100.mat",
        repo_root / "data" / "raw" / "cwru" / "CWRU_100.mat",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Official CWRU recording 100.mat is required to plot the real vibration waveforms "
        "at the top of Fig. 1 (synthetic waveforms are intentionally disallowed).\n"
        "Download 100.mat (48 kHz Normal Baseline, 3 hp / 1730 r/min) from the official "
        "CWRU Bearing Data Center (https://engineering.case.edu/bearingdatacenter) and "
        "place it at data/raw/cwru/100.mat, or pass --cwru-mat PATH."
    )


def build(cwru_mat_path: Path, out_dir: Path) -> Path:
    raw = loadmat(cwru_mat_path)
    for key in ("X100_DE_time", "X100_FE_time"):
        if key not in raw:
            raise KeyError(f"Expected channel '{key}' in {cwru_mat_path}")
    bearing = [np.asarray(raw[k]).reshape(-1)[:2048] for k in ("X100_DE_time", "X100_FE_time")]
    assert all(v.shape == (2048,) and np.isfinite(v).all() for v in bearing)

    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.set_axis_off()
    labels = []

    def text(x, y, value, size=6.6, color=INK, weight="normal", **kwargs):
        artist = ax.text(
            x, y, value, fontsize=size, color=color, fontweight=weight,
            ha=kwargs.pop("ha", "center"), va=kwargs.pop("va", "center"),
            linespacing=1.12, **kwargs,
        )
        labels.append(artist)
        return artist

    def box(x, y, width, height, fill="white", edge=BORDER, dashed=False, lw=0.65):
        patch = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0,rounding_size=2",
            linewidth=lw, facecolor=fill, edgecolor=edge,
            linestyle=(0, (3, 2)) if dashed else "-",
        )
        ax.add_patch(patch)
        return patch

    def arrow(points, color=INK, dashed=False, heads="-|>", lw=0.78):
        if len(points) > 2:
            xs, ys = zip(*points[:-1])
            ax.plot(xs, ys, color=color, linewidth=lw,
                    linestyle=(0, (3, 2)) if dashed else "-", solid_capstyle="butt")
        ax.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle=heads, mutation_scale=6.8,
            linewidth=lw, color=color, linestyle=(0, (3, 2)) if dashed else "-",
            shrinkA=0, shrinkB=0,
        ))

    def plot_axes(x, y, width, height):
        return fig.add_axes([x / W, y / H, width / W, height / H])

    # Top measured input strip (real CWRU 100.mat DE & FE waveforms).
    box(7, 219, 501, 72, edge=BLUE)
    text(257.5, 283, r"Target vibration stream: current segment $x_i$ ($i=1,\dots,T$)", 8.6, weight="bold")
    text(13, 249, "Recorded\namplitude", 5.8, rotation=90)
    for signal, title, x, color in zip(
        bearing, ("Drive end (DE)", "Fan end (FE)"), (42, 292), (BLUE, GREEN)
    ):
        trace = plot_axes(x, 236, 206, 28)
        trace.plot(np.arange(2048), signal, linewidth=0.32, color=color)
        trace.set(xlim=(0, 2047), ylim=(-0.35, 0.35))
        trace.set_yticks([-0.2, 0, 0.2])
        trace.set_xticks([0, 1024, 2047])
        trace.tick_params(labelsize=5.8, length=2, width=0.4, pad=1.3)
        trace.spines[["top", "right"]].set_visible(False)
        trace.set_title(title, fontsize=6.8, loc="left", pad=1.8)
        trace.set_xlabel("Sample index", fontsize=6.0, labelpad=1.0)

    # Decoupling banner.
    arrow([(65, 219), (65, 198)])
    arrow([(454.5, 219), (454.5, 198)])
    text(257.5, 208.5,
         "Independent supervision: frozen source models never read the evolving linear head",
         7.0, color=BLUE, weight="bold")

    # Four main pipeline panels (y = 44 .. 198).
    panels = [
        (7,   116, "1. Frozen Source\nModels",               BLUE),
        (135, 120, "2. Candidate Verification\n& Dynamic Graph",  BLUE),
        (267, 122, "3. Coverage-Aware\nAdaptation",           RED),
        (401, 107, "4. Classifier Update\n& Test Inference", GREEN),
    ]
    for x, w, title, edge in panels:
        box(x, 44, w, 154, edge=edge)
        text(x + w / 2, 186.5, title, 7.3, weight="bold")

    # Panel 1: Frozen Source Models.
    box(13, 134, 104, 41, PALE_BLUE, BLUE)
    text(65, 167.5, r"Random Forest $H_s$", 6.9, weight="bold")
    text(65, 156.5, "11 descriptors (frozen)", 5.8)
    text(65, 143.5, r"$\mathbf{p}_i^s,\; h_i=\arg\max_k p_i^s(k)$", 6.2)

    box(13, 91, 104, 39, PALE_GREEN, GREEN)
    text(65, 123, r"Experts $\{E_1,\dots,E_K\}$", 6.9, weight="bold")
    text(65, 112, "Frozen MOMENT + per-class decoders", 5.25)
    text(65, 99.5, r"$\mathbf{e}_i^r,\; \mathbf{q}_i^{\mathrm{exp}},\; b_i,\; g_i$", 6.4)

    box(13, 49, 104, 38, PALE_GRAY, GRAY)
    text(65, 80, r"1D-ResNet-18 $f_0$", 6.9, weight="bold")
    text(65, 69, r"Read-only head $(\mathbf{W}_0,\mathbf{b}_0)$", 5.8)
    text(65, 57, r"$\mathbf{z}_i=f_0(x_i),\; \mathbf{p}_i^0$", 6.4)

    # Panel 2: Candidate Verification & Dynamic Graph.
    box(141, 134, 108, 41, PALE_BLUE, BLUE)
    text(195, 167.5, "Verification & Evidence Record", 5.75, weight="bold")
    text(195, 156, r"$s_i>0 \Leftrightarrow h_i=b_i,\ g_i>0$", 6.1)
    text(195, 143.5, r"Retrieve $\mathcal{G}_{i-1}$ before insertion", 5.55, color=BLUE)

    box(141, 98, 108, 32, "white", BORDER)
    text(195, 124, r"Top-$k_{\mathrm{NN}}$ neighbors + 1-hop links (active nodes $\leq 3KM$)", 4.45, weight="bold")
    nodes = [(157, 107), (176, 115), (195, 105), (214, 115), (233, 107)]
    for i, j in [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4)]:
        ax.plot([nodes[i][0], nodes[j][0]], [nodes[i][1], nodes[j][1]],
                color="#7B8C99", linewidth=0.65, zorder=2)
    for (nx, ny), c in zip(nodes, (BLUE, GREEN, RED, BLUE, GREEN)):
        ax.add_patch(Circle((nx, ny), 2.7, facecolor="white", edgecolor=c,
                            linewidth=0.85, zorder=3))

    for cx, title, fill, col in [
        (141, "Support\ncache", PALE_BLUE, BLUE),
        (178, "Alignment\ncache", PALE_GREEN, GREEN),
        (215, "Negative\ncache", PALE_RED, RED),
    ]:
        box(cx, 71, 34, 23, fill, col)
        text(cx + 17, 82.5, title, 5.7, weight="bold")

    box(141, 49, 108, 19, PALE_BLUE, BLUE)
    text(195, 58.5, r"$a_i=R_i\rho_i,\quad I_i^+,\quad r_{ik}$", 6.1)

    arrow([(117, 155), (141, 155)])
    arrow([(117, 110), (129, 110), (129, 145), (141, 145)])
    arrow([(195, 134), (195, 130)])
    arrow([(195, 98), (195, 94)])
    arrow([(195, 71), (195, 68)])

    # Panel 3: Coverage-Aware Adaptation.
    box(273, 113, 110, 62, PALE_BLUE, BLUE)
    text(328, 167.5, "Feedback Construction", 6.6, weight="bold", color=BLUE)
    text(328, 155.5, r"Soft target $\mathbf{q}_i(a_i,r_{ik})$", 6.0)
    text(328, 144, r"Update scaling $u_i\in[0,1]$", 6.0)
    text(328, 131.5, r"$\eta_i=s_i u_i,\quad \alpha_i=10^{-4}(0.5+0.5u_i)$", 5.8)
    text(328, 120, "Target, weight, and learning rate", 5.4, color=GRAY)

    box(273, 49, 110, 59, PALE_RED, RED)
    text(328, 100.5, "Class Coverage Correction", 5.9, weight="bold", color=RED)
    text(328, 89.5, r"Class reweighting $r_{ik}$ from $P_k$", 5.8)
    text(328, 78.5, r"Online offset $\mathbf{o}_{i-1}$ from $F_{i-1,k}$", 5.7)
    text(328, 67, r"Final bias adjustment $\mathbf{b}_*$ ($\lambda$)", 5.5)
    text(328, 56, "Mitigates selective bias", 5.5, color=RED)

    arrow([(249, 59), (261, 59), (261, 144), (273, 144)], color=BLUE)
    arrow([(249, 55), (265, 55), (265, 89), (273, 89)], color=GREEN)

    # Panel 4: Classifier Update & Test Inference.
    box(407, 113, 95, 62, PALE_GREEN, GREEN)
    text(454.5, 167.5, "Online Linear-Head Update", 6.2, weight="bold", color=GREEN)
    text(454.5, 156, r"Trainable $(\mathbf{W},\mathbf{b})$", 5.9)
    text(454.5, 144, r"$\mathbf{p}_i=\mathrm{softmax}(\mathbf{W}\mathbf{z}_i+\mathbf{b}+\mathbf{o}_{i-1})$", 4.85)
    text(454.5, 130, r"$\mathcal{L}_i=\eta_i\mathrm{CE}(\mathbf{q}_i,\mathbf{p}_i)$", 6.1)
    text(454.5, 119.5, "Single-pass adaptation", 5.5, color=GREEN)

    box(407, 49, 95, 56, PALE_GRAY, INK, dashed=True)
    text(454.5, 97.5, "Lightweight Test Path", 6.2, weight="bold")
    text(454.5, 86.5, r"Frozen $f_0$ + $(\mathbf{W}_T,\mathbf{b}_*)$", 5.8)
    text(454.5, 73.5, r"$\hat{y}=\arg\max_k(\mathbf{W}_T f_0(x)+\mathbf{b}_*)_k$", 5.1)
    text(454.5, 58, "No experts or graph at test", 5.5, color=BLUE, weight="bold")

    arrow([(383, 145), (407, 145)], color=BLUE)
    arrow([(383, 80), (395, 80), (395, 135), (407, 135)], color=RED)
    arrow([(383, 67), (407, 67)], color=RED)
    arrow([(454.5, 113), (454.5, 105)], color=GREEN)

    arrow([(65, 49), (65, 34), (328, 34), (328, 49)], color=GRAY)
    arrow([(328, 34), (454.5, 34), (454.5, 49)], color=GRAY)
    text(10, 26.5, r"Read-only prior $\mathbf{p}_j^0\ (j<i)\rightarrow\mathbf{o}_{i-1}$, $\mathbf{p}_i^0\rightarrow V_k$; frozen $\mathbf{z}_i\rightarrow$ head",
         5.15, color=GRAY, ha="left")

    arrow([(170, 44), (170, 15), (225, 15), (225, 44)], dashed=True, color=BLUE)
    text(198, 7.5,
         r"Retrieve before insertion: archive $m_i$; update caches and links via source-calibrated thresholds; update contexts & $P_k$",
         5.15, color=BLUE)

    box(401, 5, 107, 21, PALE_RED, RED)
    text(454.5, 15.5, "No target labels in adaptation;\nsource-calibrated only", 5.3, color=RED, weight="bold")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    extents = [label.get_window_extent(renderer) for label in labels]
    collisions = [
        (labels[i].get_text(), labels[j].get_text())
        for i in range(len(extents))
        for j in range(i + 1, len(extents))
        if extents[i].overlaps(extents[j])
    ]
    if collisions:
        raise ValueError(f"Overlapping native labels in Fig. 1: {collisions}")

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig1_dsteg_architecture_vector.pdf"
    png_path = out_dir / "fig1_dsteg_architecture_vector.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Built Fig. 1 -> {pdf_path}")
    return pdf_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--cwru-mat", type=Path, default=None, help="Path to official CWRU 100.mat file.")
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else (repo_root / "outputs" / "figures")
    mat_path = resolve_cwru_mat(repo_root, args.cwru_mat)
    build(mat_path, out_dir)


if __name__ == "__main__":
    main()
