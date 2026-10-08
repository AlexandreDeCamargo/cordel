from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

OUT = Path(__file__).resolve().parent.parent / "plots_paper"

BG = "#FFFFFF"
GLYPH = "#3A3F42"
LINK = "#8A9099"
EQ = "#222222"
TINTS = {
    None: ("#DFEAF5", "#2A6D9E"),
    "mut": ("#F7D9BE", "#D1762E"),
    "par": ("#D6E8D8", "#2F6E5A"),
}

MUL, ADD, ROOT = r"$\times$", r"$+$", "√"
NP, NQ = r"$n_p$", r"$n_q$"

BEFORE = (MUL, [(NP, [], None), (NQ, [], None)], None)
AFTER = (ADD, [(NP, [], None), (NQ, [], None)], "mut")
PAR_A = (ROOT, [(NP, [], None)], None)
PAR_B = (MUL, [(NP, [], "par"), (NQ, [], "par")], "par")
CHILD = (ROOT, [(MUL, [(NP, [], "par"), (NQ, [], "par")], "par")], None)

FS = 17.5
LAB_FS = 18.0
RN = 15.0
SQRT_SCALE = 1.25
DX = 2.9 * RN
DY = 3.0 * RN
GAP = 1.9 * RN
PANEL_GAP = 3.4 * RN
PAD = 10.0


def _layout(node, slot, nodes, links):
    label, kids, tint = node
    if not kids:
        x = float(slot[0]); slot[0] += 1
        nodes.append((label, x, 0, tint))
        return x, 0
    kid = [_layout(k, slot, nodes, links) for k in kids]
    x = sum(c[0] for c in kid) / len(kid)
    h = max(c[1] for c in kid) + 1
    nodes.append((label, x, h, tint))
    for cx, ch in kid:
        links.append((x, h, cx, ch))
    return x, h


def _tree(node):
    nodes, links = [], []
    _layout(node, [0], nodes, links)
    xs = [n[1] for n in nodes]
    shift = 0.5 * (min(xs) + max(xs))
    nodes = [(l, (x - shift) * DX, h, t) for l, x, h, t in nodes]
    links = [((a - shift) * DX, ah, (b - shift) * DX, bh) for a, ah, b, bh in links]
    return nodes, links, (max(xs) - min(xs)) * DX + 2 * RN, max(n[2] for n in nodes)


def _draw(ax, tree, cx, y0):
    nodes, links, _, _ = tree
    for x0, h0, x1, h1 in links:
        ax.plot([cx + x0, cx + x1], [y0 + h0 * DY, y0 + h1 * DY], "-",
                color=LINK, linewidth=0.9, zorder=1)
    for label, x, h, tint in nodes:
        face, edge = TINTS[tint]
        ax.add_patch(Circle((cx + x, y0 + h * DY), RN, facecolor=face,
                            edgecolor=edge, linewidth=1.1, zorder=2))
        big = label == ROOT
        ax.text(cx + x, y0 + h * DY - (0.02 * RN if big else 0.0), label,
                ha="center", va="center", fontsize=FS * (SQRT_SCALE if big else 1.0),
                color=GLYPH, zorder=3)


def _arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                 mutation_scale=13, linewidth=1.4, color=EQ, zorder=4))


def build():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.unicode_minus": False,
        "figure.facecolor": BG, "savefig.facecolor": BG,
    })
    before, after = _tree(BEFORE), _tree(AFTER)
    pa, pb, child = _tree(PAR_A), _tree(PAR_B), _tree(CHILD)

    mut_w = before[2] + GAP + after[2]
    par_gap = 0.5 * GAP
    par_w = pa[2] + par_gap + pb[2]
    cross_w = par_w + GAP + child[2]
    width = PAD + mut_w + PANEL_GAP + cross_w + PAD

    base = PAD + LAB_FS * 2.2
    cross_h = child[3] * DY + 2 * RN
    height = base + cross_h + PAD

    fig, ax = plt.subplots(figsize=(width / 72.0, height / 72.0))
    ax.set_xlim(0.0, width); ax.set_ylim(0.0, height)
    ax.set_aspect("equal"); ax.axis("off")

    mid = base + 0.5 * cross_h
    x = PAD + 0.5 * before[2]
    _draw(ax, before, x, mid - 0.5 * before[3] * DY)
    a0 = x + 0.5 * before[2] + 0.22 * GAP
    x += 0.5 * before[2] + GAP + 0.5 * after[2]
    _arrow(ax, a0, x - 0.5 * after[2] - 0.22 * GAP, mid)
    _draw(ax, after, x, mid - 0.5 * after[3] * DY)
    ax.text(PAD + 0.5 * mut_w, PAD, "mutation", ha="center", va="bottom",
            fontsize=LAB_FS, color=EQ)

    cx0 = PAD + mut_w + PANEL_GAP
    py = mid - 0.5 * pa[3] * DY
    _draw(ax, pa, cx0 + 0.5 * pa[2], py)
    _draw(ax, pb, cx0 + pa[2] + par_gap + 0.5 * pb[2], py)
    cxx = cx0 + par_w + GAP + 0.5 * child[2]
    _arrow(ax, cx0 + par_w + 0.22 * GAP, cxx - 0.5 * child[2] - 0.22 * GAP, mid)
    _draw(ax, child, cxx, mid - 0.5 * child[3] * DY)
    ax.text(cx0 + 0.5 * cross_w, PAD, "crossover", ha="center", va="bottom",
            fontsize=LAB_FS, color=EQ)

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    return fig, width


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig, width = build()
    p = OUT / "operators.png"
    fig.savefig(p, dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(p.with_name("operators_transparent.png"), dpi=600,
                transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"{p.name}: {width / 72.0 * 25.4:.0f} mm wide")
