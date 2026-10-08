from pathlib import Path as FilePath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.path import Path

OUT = FilePath(__file__).resolve().parent.parent / "plots_paper"
STEM = "funsearch_loop_v3"

BG = "#FFFFFF"
CARD = "#FFFFFF"
EDGE = "#5B7FB4"
INK = "#1D4E6B"
CODE = "#3A3F42"
FLOW = "#2E3338"
DASH = "#9AA3AC"
OK = "#4C9A6A"
BAD = "#C4453D"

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
FIT = ["fit params", "Powell", "16 restarts"]

CODE_FS = 8.75
LINE = 15.2
LAB_FS = 10.5
HEIGHT = 284.0

RC = {
    "font.family": "serif",
    "font.serif": ["CMU Serif", "DejaVu Serif"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
}


def _measure(lines, fs, mono=True):
    fig = plt.figure(figsize=(4.0, 1.0))
    rend = fig.canvas.get_renderer()
    out = 0.0
    for line in lines:
        if not line:
            continue
        kw = {"family": "monospace"} if mono else {}
        t = fig.text(0.5, 0.5, line, fontsize=fs, **kw)
        out = max(out, t.get_window_extent(rend).width / fig.dpi * 72.0)
        t.remove()
    plt.close(fig)
    return out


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
            ax.text(cx - 0.5 * w + 11.0, top - j * LINE, line, ha="left",
                    va="center", fontsize=CODE_FS, family="monospace",
                    color=EDGE if line.strip() == "?" else CODE, zorder=4)
    for j0, n in marks:
        ax.add_patch(FancyBboxPatch((cx - 0.5 * w + 4.0,
                                     top - (j0 + n - 1) * LINE - 0.55 * LINE),
                                    w - 8.0, (n - 1 + 1.1) * LINE,
                                    boxstyle="round,pad=0,rounding_size=2",
                                    facecolor="none", edgecolor=EDGE,
                                    linewidth=0.7, linestyle=(0, (2.5, 2.0)),
                                    zorder=5))
    return top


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


def _ortho(ax, pts, color=FLOW, dashed=False):
    clean = [p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]]
    ax.add_patch(FancyArrowPatch(path=Path(clean), arrowstyle="-|>",
                                 mutation_scale=11, linewidth=1.2, color=color,
                                 linestyle=(0, (3, 2.2)) if dashed else "solid",
                                 joinstyle="miter", zorder=6))


def _label(ax, cx, y, text, above=True):
    ax.text(cx, y, text, ha="center", va="bottom" if above else "top",
            fontsize=LAB_FS, color=INK, zorder=7)


def build():
    plt.rcParams.update(RC)
    sw = max(_measure(s, CODE_FS) for s, _ in SAMPLES) + 22.0
    sh = LINE + 20.0
    dw = max(_measure(s, CODE_FS) for s in STORED) + 22.0
    pw = _measure(PROMPT_SRC, CODE_FS) + 22.0
    ph = (len(PROMPT_SRC) - 1) * LINE + 20.0
    cw = _measure(SPEC_SRC, CODE_FS) + 22.0
    ch = (len(SPEC_SRC) - 1) * LINE + 20.0
    nw = _measure(NEW_SRC, CODE_FS) + 22.0
    nh = (len(NEW_SRC) - 1) * LINE + 20.0
    fw = _measure(FIT, 7.0, mono=False) + 22.0

    spec = (6.0 + 0.5 * cw, 214.0, cw, ch)
    prompt = (6.0 + 0.5 * pw, 76.0, pw, ph)
    llm = (152.0, 214.0, 74.0, 54.0)
    x = 214.0
    cards = [(x + 0.5 * sw, y, sw, sh) for y in (244.0, 206.0, 168.0)]
    x += sw + 14.0
    fit = (x + 0.5 * fw, 206.0, fw, 110.0)
    x += fw
    badge = x + 8.5
    x += 17.0 + 14.0
    new = (x + 0.5 * nw, 206.0, nw, nh)
    db = (270.0, 66.0, 2.0 * dw + 30.0, 2.0 * sh + 28.0)
    width = x + nw + 5.0

    fig, ax = plt.subplots(figsize=(width / 72.0, HEIGHT / 72.0))
    ax.set_xlim(0.0, width)
    ax.set_ylim(0.0, HEIGHT)
    ax.set_aspect("equal")
    ax.axis("off")

    _source(ax, spec, SPEC_SRC)
    ptop = _source(ax, prompt, PROMPT_SRC, marks=((0, 2), (3, 2)))
    _source(ax, new, NEW_SRC)
    for box, (src, _) in zip(cards, SAMPLES):
        _source(ax, box, src)

    _frame(ax, db, fill="#F7F9FB", rounding=6.0)
    dxs = [db[0] - 0.5 * dw - 5.0, db[0] + 0.5 * dw + 5.0]
    dys = [db[1] + 0.5 * sh + 4.0, db[1] - 0.5 * sh - 4.0]
    for k, src in enumerate(STORED):
        _source(ax, (dxs[k % 2], dys[k // 2], dw, sh), src, dashed=True)

    _frame(ax, llm, fill="#EDF2F8")
    for j, name in enumerate(MODELS):
        ax.text(llm[0], llm[1] + (1 - j) * 13.0, name, ha="center", va="center",
                fontsize=7.5, family="monospace", color=INK, zorder=4)
    _frame(ax, fit, fill="#EDF2F8")
    for j, line in enumerate(FIT):
        ax.text(fit[0], fit[1] + (1 - j) * 12.0, line, ha="center", va="center",
                fontsize=7.0, color=INK, zorder=4)

    _ortho(ax, [(spec[0], 214.0 - 0.5 * ch - 4.0), (spec[0], 76.0 + 0.5 * ph + 4.0)])
    _ortho(ax, [(prompt[0] + 0.5 * pw + 4.0, 116.0), (llm[0], 116.0),
                (llm[0], llm[1] - 0.5 * llm[3] - 4.0)])
    good = None
    for (cx, cy, w, h), (_, ok) in zip(cards, SAMPLES):
        _ortho(ax, [(llm[0] + 0.5 * llm[2] + 4.0, llm[1]), (206.0, llm[1]),
                    (206.0, cy), (cx - 0.5 * w - 4.0, cy)])
        _ortho(ax, [(cx + 0.5 * w + 4.0, cy), (fit[0] - 0.5 * fw - 4.0, cy)])
        _badge(ax, badge, cy, ok)
        if ok:
            good = cy
    _ortho(ax, [(badge + 11.0, good), (new[0] - 0.5 * nw - 4.0, good)])
    drop = 0.5 * (badge + 8.5 + new[0] - 0.5 * nw)
    _ortho(ax, [(badge + 8.0, good - 6.0), (drop, good - 6.0),
                (drop, db[1]), (db[0] + 0.5 * db[2] + 4.0, db[1])])
    for j, my in enumerate((ptop - 0.5 * LINE, ptop - 3.5 * LINE)):
        _ortho(ax, [(dxs[0] - 0.5 * dw - 4.0, dys[j]), (126.0 - 10.0 * j, dys[j]),
                    (126.0 - 10.0 * j, my), (prompt[0] + 0.5 * pw + 4.0, my)],
               color=DASH, dashed=True)

    _label(ax, spec[0], 214.0 + 0.5 * ch + 6.0, "specification")
    _label(ax, prompt[0], 76.0 - 0.5 * ph - 6.0, "prompt", False)
    _label(ax, llm[0], llm[1] + 0.5 * llm[3] + 6.0, "LLM")
    _label(ax, new[0], 206.0 + 0.5 * nh + 6.0, "new program")
    _label(ax, db[0], db[1] - 0.5 * db[3] - 6.0, "programs database", False)

    for artist in ax.get_children():
        artist.set_clip_on(False)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    return fig, width


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig, width = build()
    path = OUT / f"{STEM}.png"
    fig.savefig(path, dpi=600)
    fig.savefig(path.with_name(f"{STEM}_transparent.png"), dpi=600,
                transparent=True)
    fig.savefig(path.with_suffix(".svg"))
    plt.rcParams["svg.fonttype"] = "path"
    fig.savefig(OUT / f"{STEM}_outlined.svg")
    plt.close(fig)
    print(f"{STEM}: {width / 72.0 * 25.4:.0f} x {HEIGHT / 72.0 * 25.4:.0f} mm")
