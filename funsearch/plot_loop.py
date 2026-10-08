from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT = Path(__file__).resolve().parent.parent / "plots_paper"
STEM = "funsearch_loop_v2"

BG = "#FCFCFC"
CARD = "#FFFFFF"
EDGE = "#5B7FB4"
INK = "#1D4E6B"
CODE = "#3A3F42"
FLOW = "#2E3338"
DOT = "#B4BBC3"
DASH = "#9AA3AC"
OK = "#4C9A6A"
BAD = "#C4453D"
BARS = ["#8A9099", "#8A9099", "#A8244E", "#2F6E5A", "#A6761D", "#1F5B8A"]

SPEC_SRC = [
    "import numpy as np",
    "",
    "@funsearch.run",
    "def evaluate(g, data):",
    "    p = fit(g, data)",
    "    return -error(p)",
    "",
    "@funsearch.evolve",
    "def g(a, b, params):",
    "    ?",
]
PROMPT_SRC = [
    "def g_v0(a, b, p):",
    "    return (p[0]*a, ..)",
    "",
    "def g_v1(a, b, p):",
    "    return (p[0]*ab, ..)",
    "",
    "def g_v2(a, b, p):",
    "    ?",
]
NEW_SRC = [
    "def g_v2(a, b, p):",
    "    ab = a * b",
    "    s = np.sqrt(ab)",
    "    return (p[0]*ab,",
    "            p[1]*ab,",
    "            p[2]*s)",
]
SAMPLES = [
    (["def g_v2(a, b, p):", "    return (p[0]/a, ..)"], False),
    (["def g_v2(a, b, p):", "    return (p[0]*a*b, ..)"], True),
    (["def g_v2(a, b, p):", "    return (p[0]+b, ..)"], False),
]
STORED = [
    ["def g(a, b, p):", "    return (p[0]*a, ..)"],
    ["def g(a, b, p):", "    return (p[0]*ab, ..)"],
    ["def g(a, b, p):", "    return (p[0]*a+b, ..)"],
    ["def g(a, b, p):", "    return (p[0]*b**2, ..)"],
]
MODELS = ["gpt-oss-120b", "qwen", "deepseek-r1-70b"]

CODE_FS = 5.4
LINE = 9.4
LAB_FS = 9.0
MID = 152.0
HEIGHT = 300.0

RC = {
    "font.family": "serif",
    "font.serif": ["CMU Serif", "DejaVu Serif"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
}


def _measure(lines, fs):
    fig = plt.figure(figsize=(4.0, 1.0))
    rend = fig.canvas.get_renderer()
    out = 0.0
    for line in lines:
        if not line:
            continue
        t = fig.text(0.5, 0.5, line, fontsize=fs, family="monospace")
        out = max(out, t.get_window_extent(rend).width / fig.dpi * 72.0)
        t.remove()
    plt.close(fig)
    return out


def _geometry():
    size = {k: (_measure(v, CODE_FS) + 22.0, (len(v) - 1) * LINE + 20.0)
            for k, v in (("spec", SPEC_SRC), ("prompt", PROMPT_SRC), ("new", NEW_SRC))}
    sw = max(_measure(src, CODE_FS) for src, _ in SAMPLES) + 22.0
    sh = LINE + 20.0
    dw = max(_measure(src, CODE_FS) for src in STORED) + 22.0
    g, x = {}, 5.0
    for key, gap in (("spec", 6.0), ("prompt", 6.0)):
        w, h = size[key]
        g[key] = (x + 0.5 * w, MID if key == "spec" else MID - 12.0, w, h)
        x += w + gap
    g["llm"] = (x + 37.0, 244.0, 74.0, 54.0)
    x += 74.0 + 12.0
    g["cards"] = [(x + 0.5 * sw, y, sw, sh) for y in (282.0, 244.0, 206.0)]
    x += sw + 40.0
    w, h = size["new"]
    g["new"] = (x + 0.5 * w, MID, w, h)
    g["stored"] = [(0.0, 0.0, dw, sh)]
    g["db"] = (318.0, 62.0, 2.0 * dw + 30.0, 2.0 * sh + 28.0)
    return g, x + w + 6.0


def _frame(ax, box, fill=CARD, rounding=4.0, dashed=False):
    cx, cy, w, h = box
    ax.add_patch(FancyBboxPatch((cx - 0.5 * w, cy - 0.5 * h), w, h,
                                boxstyle=f"round,pad=0,rounding_size={rounding}",
                                facecolor=fill, edgecolor=EDGE,
                                linewidth=0.8 if dashed else 1.3,
                                linestyle=(0, (2.5, 2.0)) if dashed else "solid",
                                zorder=3))


def _source(ax, box, src, marks=(), dashed=False):
    cx, cy, w, h = box
    _frame(ax, box, dashed=dashed)
    top = cy + 0.5 * h - 10.0
    for j, line in enumerate(src):
        if line:
            ax.text(cx - 0.5 * w + 11.0, top - j * LINE, line, ha="left", va="center",
                    fontsize=CODE_FS, family="monospace",
                    color=EDGE if line.strip() == "?" else CODE, zorder=4)
    for j0, n in marks:
        ax.add_patch(FancyBboxPatch((cx - 0.5 * w + 4.0,
                                     top - (j0 + n - 1) * LINE - 0.55 * LINE),
                                    w - 8.0, (n - 1 + 1.1) * LINE,
                                    boxstyle="round,pad=0,rounding_size=2",
                                    facecolor="none", edgecolor=EDGE, linewidth=0.7,
                                    linestyle=(0, (2.5, 2.0)), zorder=5))


def _bars(ax, box, n, seed):
    cx, cy, w, h = box
    _frame(ax, box)
    rng = np.random.default_rng(seed)
    step = (h - 12.0) / max(n - 1, 1)
    top = cy + 0.5 * h - 6.0
    for j in range(n):
        y = top - j * step
        ax.plot(cx - 0.5 * w + 7.0, y, "o", markersize=1.0, color=DOT,
                markeredgewidth=0.0, zorder=4)
        ind = float(rng.choice([0.0, 3.5, 3.5]))
        ax.plot([cx - 0.5 * w + 11.0 + ind,
                 cx - 0.5 * w + 11.0 + ind + rng.uniform(0.34, 0.70) * (w - 15.0)],
                [y, y], "-", color=str(rng.choice(BARS)), linewidth=1.4,
                solid_capstyle="round", zorder=4)


def _badge(ax, cx, cy, good):
    ax.add_patch(Circle((cx, cy), 8.5, facecolor=OK if good else BAD,
                        edgecolor="none", zorder=5))
    if good:
        ax.plot([cx - 3.4, cx - 1.1, cx + 3.6], [cy + 0.3, cy - 2.4, cy + 2.9], "-",
                color="white", linewidth=1.5, solid_capstyle="round",
                solid_joinstyle="round", zorder=6)
    else:
        for sx in (1.0, -1.0):
            ax.plot([cx - 2.7 * sx, cx + 2.7 * sx], [cy - 2.7, cy + 2.7], "-",
                    color="white", linewidth=1.5, solid_capstyle="round", zorder=6)


def _database(ax, box, cw, ch):
    cx, cy, w, h = box
    _frame(ax, box, fill="#F7F9FB", rounding=6.0)
    xs = [cx - 0.5 * cw - 5.0, cx + 0.5 * cw + 5.0]
    ys = [cy + 0.5 * ch + 4.0, cy - 0.5 * ch - 4.0]
    for k, src in enumerate(STORED):
        _source(ax, (xs[k % 2], ys[k // 2], cw, ch), src, dashed=True)
    return xs, ys[0] + 0.5 * ch


def _arrow(ax, p0, p1, rad=0.0, color=FLOW, dashed=False):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                                 linewidth=1.2, color=color,
                                 connectionstyle=f"arc3,rad={rad}",
                                 linestyle=(0, (3, 2.2)) if dashed else "solid",
                                 zorder=6))


def _label(ax, cx, y, text, above=True):
    ax.text(cx, y, text, ha="center", va="bottom" if above else "top",
            fontsize=LAB_FS, color=INK, zorder=7)


def build():
    plt.rcParams.update(RC)
    g, width = _geometry()
    fig, ax = plt.subplots(figsize=(width / 72.0, HEIGHT / 72.0))
    ax.set_xlim(0.0, width)
    ax.set_ylim(0.0, HEIGHT)
    ax.set_aspect("equal")
    ax.axis("off")

    _source(ax, g["spec"], SPEC_SRC)
    _source(ax, g["prompt"], PROMPT_SRC, marks=((0, 2), (3, 2)))
    _source(ax, g["new"], NEW_SRC)
    for box, (src, _) in zip(g["cards"], SAMPLES):
        _source(ax, box, src)
    db_x, db_top = _database(ax, g["db"], g["stored"][0][2], g["stored"][0][3])

    lx, ly, lw, lh = g["llm"]
    _frame(ax, g["llm"], fill="#EDF2F8")
    for j, name in enumerate(MODELS):
        ax.text(lx, ly + (1 - j) * 13.0, name, ha="center", va="center",
                fontsize=7.5, family="monospace", color=INK, zorder=4)

    sx, sy, sw_, sh_ = g["spec"]
    px, py, pw, ph = g["prompt"]
    _arrow(ax, (sx + 0.5 * sw_ + 4.0, MID), (px - 0.5 * pw - 4.0, MID - 10.0))
    _arrow(ax, (px + 0.5 * pw - 8.0, py + 0.5 * ph + 4.0), (lx - 0.5 * lw - 4.0, ly - 6.0))
    good = None
    for i, ((cx, cy, w, h), (_, ok)) in enumerate(zip(g["cards"], SAMPLES)):
        _arrow(ax, (lx + 0.5 * lw + 4.0, ly), (cx - 0.5 * w - 5.0, cy), rad=(i - 1) * 0.16)
        bx, by = cx + 0.5 * w + 11.0, cy
        _badge(ax, bx, by, ok)
        if ok:
            good = (bx, by)

    dx, dy, dw_, dh_ = g["db"]
    nx, ny, nw, nh = g["new"]
    _arrow(ax, (good[0] - 8.0, good[1] - 10.0),
           (dx + 0.5 * dw_ - 30.0, dy + 0.5 * dh_ + 5.0), rad=-0.30)
    _arrow(ax, (good[0] + 6.0, good[1] - 10.0), (nx - 0.5 * nw - 4.0, ny + 14.0), rad=-0.20)
    for j, sxx in enumerate(db_x):
        _arrow(ax, (sxx, db_top + 4.0),
               (px - 0.5 * pw + 26.0 + 46.0 * j, py - 0.5 * ph - 4.0),
               rad=-0.12, color=DASH, dashed=True)

    _label(ax, sx, sy + 0.5 * sh_ + 6.0, "specification")
    _label(ax, px, py + 0.5 * ph + 6.0, "prompt")
    _label(ax, lx, ly + 0.5 * lh + 6.0, "LLM")
    _label(ax, nx, ny + 0.5 * nh + 6.0, "new program")
    _label(ax, dx, dy - 0.5 * dh_ - 6.0, "programs database", False)

    for artist in ax.get_children():
        artist.set_clip_on(False)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    return fig, width


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig, width = build()
    path = OUT / f"{STEM}.png"
    fig.savefig(path, dpi=600)
    fig.savefig(path.with_suffix(".svg"))
    plt.rcParams["svg.fonttype"] = "path"
    fig.savefig(OUT / f"{STEM}_outlined.svg")
    plt.close(fig)
    print(f"{path.name}: {width / 72.0 * 25.4:.0f} mm wide")
