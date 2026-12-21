"""Build Paper Fig. 2 (fig2_dsteg_mechanism_vector.pdf) as native vector art.

Zero external data required.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

W, H = 515.0, 266.0
BLUE, GREEN, RED, GRAY = "#2166AC", "#16826B", "#C45148", "#677885"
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


def build(out_dir: Path) -> Path:
    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.set_axis_off()
    labels = []

    def text(x, y, value, size=6.3, color=INK, weight="normal", **kwargs):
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

    panels = [
        (6,   146, "(a) Evidence record",                          BLUE),
        (158, 192, "(b) Global retrieval & bounded caches",        BLUE),
        (356, 153, "(c) Feedback and classifier update",           RED),
    ]
    for x, width, title, edge in panels:
        box(x, 22, width, 236, edge=edge)
        text(x + width / 2, 248, title, 7.5, weight="bold")

    box(12, 166, 134, 70, PALE_BLUE, BLUE)
    text(79, 229, "Fixed verification data", 6.8, weight="bold")
    rows = [
        "Stream index $i$ & descriptors",
        r"RF distribution $\mathbf{p}_i^s$, hypothesis $h_i$",
        r"Expert errors $\mathbf{e}_i^r$, gap $g_i$",
        "Condition & residual embeddings",
        r"Event evidence $S_i,\; C_i,\; U_i$",
    ]
    for idx, row in enumerate(rows):
        text(18, 216.5 - 10.5 * idx, row, 5.8, ha="left")
    ax.plot([79, 79], [166, 158], color=BORDER, linewidth=0.65)

    box(12, 91, 134, 67, edge=BORDER, dashed=True)
    text(79, 150.5, "Updatable retrieval context", 6.6, weight="bold")
    box(16, 98, 60, 45, PALE_BLUE, BLUE)
    text(46, 136, "Environment", 6.2, weight="bold")
    text(46, 122.5, "Condition", 5.8)
    text(46, 113.5, "Residual", 5.8)
    text(46, 104.5, "descriptors", 5.6)

    box(82, 98, 60, 45, PALE_GREEN, GREEN)
    text(112, 136, "Evidence", 6.2, weight="bold")
    for idx, row in enumerate(["RF hypothesis", "Expert state", "Top-two ranks", r"$S/C/U$ profile"]):
        text(112, 126.5 - 7.5 * idx, row, 5.6)

    box(12, 27, 134, 59, edge=BORDER)
    text(79, 79, "Five typed bidirectional links", 6.5, weight="bold")
    centre = (38, 49)
    neighbours = [(20, 62), (56, 62), (20, 36), (56, 36)]
    link_styles = [
        ("Support", GREEN, "-"),
        ("Contradiction", RED, "-"),
        ("Confusion", GRAY, "-"),
        ("Condition similarity", BLUE, "-"),
        ("Residual similarity", BLUE, (0, (2, 1.5))),
    ]
    for (nx, ny), (_, color, style) in zip(neighbours, link_styles[:4]):
        ax.plot([centre[0], nx], [centre[1], ny], color=color, linewidth=0.9, linestyle=style)
    ax.plot([20, 20], [62, 36], color=BLUE, linewidth=0.9, linestyle=link_styles[4][2])
    for nx, ny in [centre, *neighbours]:
        ax.add_patch(Circle((nx, ny), 2.8, facecolor="white", edgecolor=INK, linewidth=0.7, zorder=3))
    for idx, (name, color, style) in enumerate(link_styles):
        ly = 68 - 7.6 * idx
        ax.plot([68, 79], [ly, ly], color=color, linewidth=0.9, linestyle=style)
        text(82, ly, name, 5.7, ha="left")

    box(207, 217, 94, 19, PALE_BLUE, BLUE)
    text(254, 226.5, r"Query representation $\bar{\mathbf{v}}_i^q$", 6.2, weight="bold")
    arrow([(146, 226.5), (207, 226.5)])

    ax.plot([254, 254], [217, 198], color=INK, linewidth=0.78)
    ax.plot([192, 316], [198, 198], color=INK, linewidth=0.78)
    text(257, 207, r"Top-$k_{\mathrm{NN}}$ neighbors, 1-hop links", 5.45, ha="left")

    caches = [
        (164, "Support cache",   ("agreement", r"$h_i=b_i,\ g_i>\tau_g$"), PALE_BLUE, BLUE),
        (225, "Alignment cache", ("nearest to", "prototype"),          PALE_GREEN, GREEN),
        (286, "Negative cache",  ("contradiction,", "confusion"),       PALE_RED, RED),
    ]
    for cx, name, desc, fill, col in caches:
        box(cx, 155, 58, 32, fill, col)
        text(cx + 29, 179.5, name, 6.1, weight="bold")
        text(cx + 29, 169.5, desc[0], 5.6)
        text(cx + 29, 161.5, desc[1], 5.6)
        arrow([(cx + 29, 198), (cx + 29, 187)])
        arrow([(cx + 29, 155), (cx + 29, 143)])

    box(164, 121, 119, 22, PALE_BLUE, BLUE)
    text(223.5, 132, r"Merge, deduplicate, top $M$", 6.0)
    box(286, 121, 58, 22, PALE_RED, RED)
    text(315, 132, r"Keep top $M$", 6.0)
    arrow([(223.5, 121), (223.5, 110)])
    arrow([(315, 121), (315, 110)])

    box(164, 27, 180, 83, edge=BORDER)
    text(254, 102.5, r"Retrieved evidence for $h_i$ (active nodes $\leq 3KM$)", 6.1, weight="bold")
    for ex, sym, ename in [(216, "sup", "support"), (284, "ctr", "contradiction"), (324, "cnf", "confusion")]:
        text(ex, 90.5, rf"$\mathcal{{E}}_i^{{\mathrm{{{sym}}}}}$", 7.0)
        text(ex, 80, ename, 5.5)
        arrow([(ex, 75.5), (ex, 66)])

    box(169, 30, 170, 36, PALE_BLUE, BLUE)
    text(254, 54.5,
         r"$R_i=\dfrac{1+\mathcal{E}_i^{\mathrm{sup}}}{2+\mathcal{E}_i^{\mathrm{sup}}+\mathcal{E}_i^{\mathrm{ctr}}+\mathcal{E}_i^{\mathrm{cnf}}},\quad \rho_i=\dfrac{N_i}{1+N_i}$",
         6.4)
    text(254, 37.5, r"Mixing coeff. $a_i=R_i\rho_i$, relative class support $r_{ik}$ ($P_k$)", 5.25)

    arrow([(339, 48), (352.5, 48), (352.5, 223), (361, 223)], color=BLUE)

    box(361, 210, 68, 26, PALE_GREEN, GREEN)
    text(395, 228, "Evidence statistics", 6.0, weight="bold")
    text(395, 217, r"$a_i,\; I_i^+,\; r_{ik}$", 6.4)

    box(435, 210, 68, 26, PALE_BLUE, BLUE)
    text(469, 228, "Current verification", 5.7, weight="bold")
    text(469, 217, r"$s_i>0 \Leftrightarrow h_i=b_i,\ g_i>0$", 5.8)

    box(361, 146, 142, 55, PALE_BLUE, BLUE, lw=0.65)
    text(432, 194, "Feedback targets and weights", 6.1, weight="bold", color=BLUE)
    text(432, 181, r"$\tilde{\mathbf{q}}_i=(1-a_i)\mathbf{q}_i^{\mathrm{exp}}+a_i\mathbf{p}_i^s \;\to\; \mathbf{q}_i\,(r_{ik})$", 5.9)
    text(432, 167.5, r"$u_i=1$ if $I_i^+=1$, else $\mathrm{clip}_{[0,1]}(a_i/\bar{a}_{ih})$", 5.6)
    text(432, 154.5, r"$\eta_i=s_i u_i,\qquad \alpha_i=10^{-4}(0.5+0.5u_i)$", 5.9)
    arrow([(395, 210), (395, 201)], color=GREEN)
    arrow([(469, 210), (469, 201)], color=BLUE)

    box(361, 79, 142, 60, PALE_RED, RED, lw=0.65)
    text(432, 132, "Class coverage and head update", 6.0, weight="bold", color=RED)
    text(432, 119.5, r"Offset $\mathbf{o}_{i-1}$ from prior $\mathbf{p}_j^0$ ($F_{i-1,k}$)", 5.65)
    text(432, 106, r"$\mathcal{L}_i=\eta_i\mathrm{CE}(\mathbf{q}_i,\mathrm{softmax}(\mathbf{W}\mathbf{z}_i+\mathbf{b}+\mathbf{o}_{i-1}))$", 5.4)
    text(432, 90, r"Stream-end $\mathbf{b}_*=(1-\lambda)(\mathbf{b}_T+\mathbf{o}_T)+\lambda(\mathbf{b}_T-\mathbf{W}_T\bar{\mathbf{z}})$", 5.1)
    arrow([(432, 146), (432, 139)], color=BLUE)

    box(361, 51, 38, 22, PALE_GRAY, GRAY)
    text(380, 62, "Frozen $f_0$", 5.8)
    box(406, 51, 56, 22, PALE_GREEN, GREEN)
    text(434, 62, r"Head $(\mathbf{W}_T,\mathbf{b}_*)$", 5.8, weight="bold")
    box(469, 51, 34, 22, "white", BORDER)
    text(486, 62, r"$\hat{y}(x)$", 6.4, weight="bold")
    arrow([(399, 62), (406, 62)])
    arrow([(462, 62), (469, 62)])
    arrow([(432, 79), (432, 73)], color=RED)

    box(361, 27, 142, 19, PALE_RED, RED)
    text(432, 36.5, "Adapting head output never feeds verification or offsets", 5.4, color=RED)

    arrow([(432, 22), (432, 13), (254, 13), (254, 22)], dashed=True, color=BLUE)
    text(343, 6.0,
         r"Retrieve $\mathcal{G}_{i-1}$ before insertion $\rightarrow$ archive, link & update $P_k$; then update head",
         5.75, color=BLUE)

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
        raise ValueError(f"Overlapping native labels in Fig. 2: {collisions}")

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig2_dsteg_mechanism_vector.pdf"
    png_path = out_dir / "fig2_dsteg_mechanism_vector.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Built Fig. 2 -> {pdf_path}")
    return pdf_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else (repo_root / "outputs" / "figures")
    build(out_dir)


if __name__ == "__main__":
    main()
