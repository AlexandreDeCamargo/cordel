from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

OUT = Path(__file__).resolve().parent.parent / "plots_paper"

BG = "#FCFCFC"
NODE_FILL = "#DFEAF5"
NODE_EDGE = "#2A6D9E"
GLYPH = "#3A3F42"
LINK = "#8A9099"
EQ = "#1C6090"

MUL = r"$\times$"
ROOT = "\u221a"
PRODUCT = (MUL, [(r"$n_p$", []), (r"$n_q$", [])])

TREES = [
    (r"$\Delta^{J}_{pq} = -2\,n_p n_q$", (MUL, [(r"$c$", []), PRODUCT])),
    (r"$\Delta^{K}_{pq} = n_p n_q$", PRODUCT),
    (r"$\Delta^{L}_{pq} = \sqrt{n_p n_q}$", (ROOT, [PRODUCT])),
]

FS = 9.0
EQ_FS = 10.0
RN = 12.0
SQRT_SCALE = 1.25
SQRT_DROP = 0.02
DX = 3.2 * RN
DY = 3.0 * RN
COL_PAD = 20.0
COL_GAP = 26.0


def _layout(node, slot, nodes, links):
    label, kids = node
    if not kids:
        x = float(slot[0])
        slot[0] += 1
        nodes.append((label, x, 0))
        return x, 0
    kid = [_layout(k, slot, nodes, links) for k in kids]
    x = sum(c[0] for c in kid) / len(kid)
    h = max(c[1] for c in kid) + 1
    nodes.append((label, x, h))
    for cx, ch in kid:
        links.append((x, h, cx, ch))
    return x, h


def _tree(node):
    nodes, links = [], []
    _layout(node, [0], nodes, links)
    xs = [n[1] for n in nodes]
    shift = 0.5 * (min(xs) + max(xs))
    nodes = [(l, (x - shift) * DX, h) for l, x, h in nodes]
    links = [((a - shift) * DX, ah, (b - shift) * DX, bh) for a, ah, b, bh in links]
    span = (max(xs) - min(xs)) * DX
    depth = max(n[2] for n in nodes)
    return nodes, links, span, depth


def _measure(strings, fs):
    fig = plt.figure(figsize=(4.0, 1.0))
    rend = fig.canvas.get_renderer()
    out = []
    for s in strings:
        t = fig.text(0.5, 0.5, s, fontsize=fs)
        out.append(t.get_window_extent(rend).width / fig.dpi * 72.0)
        t.remove()
    plt.close(fig)
    return out


def build():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
    })
    laid = [(eq,) + _tree(t) for eq, t in TREES]
    eq_w = _measure([e for e, *_ in laid], EQ_FS)
    cols = [max(s + 2.0 * RN, w + 8.0)
            for (_, _, _, s, _), w in zip(laid, eq_w)]
    width = sum(cols) + (len(cols) - 1) * COL_GAP + 2.0 * COL_PAD
    depth = max(d for *_, d in laid)

    y_leaf = 22.0 + 2.6 * EQ_FS + RN
    height = y_leaf + depth * DY + RN + 20.0

    fig, ax = plt.subplots(figsize=(width / 72.0, height / 72.0))
    ax.set_xlim(0.0, width)
    ax.set_ylim(0.0, height)
    ax.set_aspect("equal")
    ax.axis("off")

    left = COL_PAD
    for k, (eq, nodes, links, _, _) in enumerate(laid):
        cx = left + 0.5 * cols[k]
        left += cols[k] + COL_GAP
        for x0, h0, x1, h1 in links:
            ax.plot([cx + x0, cx + x1], [y_leaf + h0 * DY, y_leaf + h1 * DY],
                    "-", color=LINK, linewidth=0.9, zorder=1)
        for label, x, h in nodes:
            ax.add_patch(Circle((cx + x, y_leaf + h * DY), RN, facecolor=NODE_FILL,
                                edgecolor=NODE_EDGE, linewidth=1.1, zorder=2))
            big = label == ROOT
            ax.text(cx + x, y_leaf + h * DY - (SQRT_DROP * RN if big else 0.0), label,
                    ha="center", va="center", fontsize=FS * (SQRT_SCALE if big else 1.0),
                    color=GLYPH, zorder=3)
        ax.text(cx, 22.0, eq, ha="center", va="bottom", fontsize=EQ_FS,
                color=EQ, zorder=3)

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    return fig, width


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig, width = build()
    path = OUT / "jkl_trees.png"
    fig.savefig(path, dpi=600)
    plt.close(fig)
    print(f"{path.name}: {width / 72.0 * 25.4:.0f} mm wide")
