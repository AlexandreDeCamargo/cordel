from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, FancyArrowPatch

OUT = Path(__file__).resolve().parent.parent / "plots_paper"

BG = "#FFFFFF"
INK = "#1D4E6B"
EXPR = "#222222"
FLOW = "#1F62B8"
RESET = "#E8871A"

PALETTE = [
    ("#F1B9B5", "#A8244E"),
    ("#E8CEA6", "#A6761D"),
    ("#C5D8C6", "#2F6E5A"),
    ("#B5D8E8", "#1F5B8A"),
]

POOLS = [
    [r"$n_p n_q$", r"$n_p + n_q$", r"$-2n_pn_q$", r"$n_p^2 n_q$", r"$n_p^3$"],
    [r"$\sqrt{n_p}$", r"$n_p n_q$", r"$n_q\sqrt{n_p}$", r"$n_p^2$", r"$n_p^{3/2}$"],
    [r"$n_p - n_q$", r"$\sqrt{n_q}$", r"$n_p n_q^2$", r"$n_q^2$", r"$n_q^3$"],
    [r"$n_p^2$", r"$n_q/n_p$", r"$n_p^2 n_q$", r"$\sqrt{n_p n_q}$", r"$n_q^{3/2}$"],
]

FX = {
    3: [(0.22, 0, 0.00), (0.78, 0, 0.18), (0.50, 1, 0.00)],
    4: [(0.24, 0, 0.00), (0.76, 0, 0.23), (0.19, 1, 0.23), (0.81, 1, 0.00)],
}
MIG = {
    3: [(0, 2, 0.20)],
    4: [(0, 3, 0.18), (1, 2, -0.18)],
}

CFG_TWO = dict(panels=2, reset_panel=1, reset_keeps=1,
               reset_label=False, arrow_k=1.45, gap_k=1.5,
               islands=3, per_island=2, seed_panel=False, title=False,
               fs=10.6, cap_fs=9.9, title_fs=10.5, r=29.0, hpad=6.0,
               vsep=2.25, fig_w=0.0)
CFG_TWO_BARE = dict(CFG_TWO, flow_caption=False, gap_k=1.25, arrow_k=0.95)
CFG = dict(panels=3, islands=3, per_island=2, seed_panel=False, title=False,
           fs=10.6, cap_fs=9.9, title_fs=10.5, r=29.0, hpad=6.0,
           vsep=2.25, fig_w=0.0)


def _mix(c1, c2, t):
    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    return tuple(a + (b - a) * t)


def _rows(n, sp):
    return [0.0] if n == 1 else [0.5 * (n - 1) * sp - j * sp for j in range(n)]


def _geom(cfg):
    r, n_i, n_p = cfg["r"], cfg["islands"], cfg["panels"]
    fx = FX[n_i]
    same = [abs(fx[a][0] - fx[b][0]) for a in range(n_i) for b in range(n_i)
            if a != b and fx[a][1] == fx[b][1]]
    panel_w = (2.0 * r + cfg["hpad"]) / min(same)
    gap = cfg.get("gap_k", 0.9) * r
    pad, tail = 3.0, 0.30 * r
    need = 2.0 * pad + n_p * panel_w + (n_p - 1) * gap + tail
    fig_w = max(cfg["fig_w"], need / 72.0)
    width = fig_w * 72.0
    x0 = 0.5 * (width - (need - 2.0 * pad)) - pad
    xs = [x0 + pad + k * (panel_w + gap) for k in range(n_p)]

    band = (1.6 * cfg["cap_fs"] + 10.0) if cfg.get("reset_label", True) else 0.0
    bot_y = 4.0 + band + r
    top_y = bot_y + cfg["vsep"] * r
    stag = max(d for _, _, d in fx) * r
    height = top_y + stag + r + (1.8 * cfg["title_fs"] if cfg["title"] else 8.0)
    return dict(panel_w=panel_w, gap=gap, xs=xs, width=width, fig_w=fig_w,
                height=height, rows=(top_y, bot_y), mid=0.5 * (top_y + bot_y),
                tail_x=xs[-1] + panel_w + 0.55 * tail)


def _centre(cfg, g, panel, island):
    fx, row, dy = FX[cfg["islands"]][island]
    y = g["rows"][row] + dy * cfg["r"]
    return np.array([g["xs"][panel] + fx * g["panel_w"], y])


def _blob(cx, cy, r, rng, n=280):
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    rad = np.ones_like(th)
    for k in (3, 4, 5, 6):
        rad += rng.uniform(0.030, 0.070) * np.cos(k * th + rng.uniform(0.0, 2.0 * np.pi))
    rad *= r / rad.mean()
    return np.column_stack([cx + rad * np.cos(th), cy + rad * np.sin(th)])


def _off(cfg, p, n_pool, k):
    steps = p - (1 if p >= cfg.get("reset_panel", cfg["panels"] - 2) else 0)
    if cfg["seed_panel"]:
        steps = max(0, steps - 1)
    return min(steps, n_pool - k)


def _plan(cfg):
    n_p, n_i, k = cfg["panels"], cfg["islands"], cfg["per_island"]
    landed = {d: s for s, d, _ in MIG[n_i]}
    rp = cfg.get("reset_panel", n_p - 2)
    mig = {d: (POOLS[s][_off(cfg, rp, len(POOLS[s]), k)], s)
           for d, s in landed.items()}
    out = {}
    for p in range(n_p):
        for i in range(n_i):
            pool = POOLS[i]
            off = _off(cfg, p, len(pool), k)
            if p == 0 and cfg["seed_panel"]:
                out[(p, i)] = [(pool[0], i)]
            elif p == rp and i in landed:
                keep = cfg.get("reset_keeps", 0)
                out[(p, i)] = ([mig[i]]
                               + [(e, i) for e in pool[off + 1:off + 1 + keep]])
            elif p > rp and i in landed:
                out[(p, i)] = [mig[i]] + [(e, i) for e in pool[off:off + k - 1]]
            else:
                out[(p, i)] = [(e, i) for e in pool[off:off + k]]
    return out


def _island(ax, cfg, g, panel, island, entries, bullets):
    face, edge = PALETTE[island]
    cx, cy = _centre(cfg, g, panel, island)
    shape = _blob(cx, cy, cfg["r"], np.random.default_rng(500 + island))
    ax.add_patch(Polygon(shape, closed=True, facecolor=face, edgecolor=edge,
                         linewidth=1.0, alpha=0.95, zorder=2))
    fs = cfg["fs"]
    for k, ((label, owner), dy) in enumerate(
            zip(entries, _rows(len(entries), 1.75 * fs))):
        col = PALETTE[owner][1]
        t = ax.text(cx + 0.55 * fs, cy + dy, label, ha="center", va="center",
                    fontsize=fs, color=EXPR, zorder=4)
        bullets.append((t, col if k == 0 else _mix(col, face, 0.45)))


def _dots(fig, ax, cfg, bullets):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for t, col in bullets:
        bb = t.get_window_extent(rend)
        x0, y0 = inv.transform((bb.x0, 0.5 * (bb.y0 + bb.y1)))
        ax.plot(x0 - 0.8 * cfg["fs"], y0, "o", markersize=0.42 * cfg["fs"],
                color=col, markeredgewidth=0.0, zorder=4)


def _flow(ax, cfg, g, x0, x1, caption=None):
    ax.add_patch(FancyArrowPatch((x0, g["mid"]), (x1, g["mid"]), arrowstyle="-|>",
                                 mutation_scale=1.9 * cfg["cap_fs"] * cfg.get("arrow_k", 1.0),
                                 linewidth=0.22 * cfg["cap_fs"] * cfg.get("arrow_k", 1.0),
                                 color=FLOW, zorder=5))
    if caption is not None:
        ax.text(0.5 * (x0 + x1), g["mid"] - 0.68 * cfg["r"], caption,
                ha="center", va="top", fontsize=cfg["cap_fs"], color=INK,
                linespacing=1.35, zorder=5)


def _migrate(ax, cfg, g, panel, src, dst, rad):
    p0, p1 = _centre(cfg, g, panel, src), _centre(cfg, g, panel, dst)
    ax.add_patch(FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle="-|>",
                                 connectionstyle=f"arc3,rad={rad}",
                                 mutation_scale=1.5 * cfg["cap_fs"],
                                 linewidth=0.17 * cfg["cap_fs"], color=RESET,
                                 shrinkA=0.95 * cfg["r"], shrinkB=0.95 * cfg["r"],
                                 zorder=5))


def build(cfg):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
    })
    g = _geom(cfg)
    fig, ax = plt.subplots(figsize=(g["fig_w"], g["fig_w"] * g["height"] / g["width"]))
    ax.set_xlim(0.0, g["width"])
    ax.set_ylim(0.0, g["height"])
    ax.set_aspect("equal")
    ax.axis("off")

    plan, bullets = _plan(cfg), []
    for p in range(cfg["panels"]):
        for i in range(cfg["islands"]):
            _island(ax, cfg, g, p, i, plan[(p, i)], bullets)

    rp = cfg.get("reset_panel", cfg["panels"] - 2)
    inset = 0.16 * g["gap"]
    for k in range(cfg["panels"] - 1):
        x0 = g["xs"][k] + g["panel_w"] + inset
        x1 = g["xs"][k + 1] - inset
        bare = (cfg["panels"] >= 4 and k == rp - 1) \
            or not cfg.get("flow_caption", True)
        _flow(ax, cfg, g, x0, x1, None if bare else "evolve\nseparately")

    for src, dst, rad in MIG[cfg["islands"]]:
        _migrate(ax, cfg, g, rp, src, dst, rad)
    if cfg.get("reset_label", True):
        ax.text(g["xs"][rp] + 0.5 * g["panel_w"], 4.0, "reset islands",
                ha="center", va="bottom", fontsize=cfg["cap_fs"] * 1.3,
                color=RESET, zorder=5)

    ax.text(g["tail_x"], g["mid"], r"$\cdots$", ha="center", va="center",
            fontsize=1.5 * cfg["cap_fs"], color=INK)

    if cfg["title"]:
        ax.text(0.5 * g["width"], g["height"] - 1.1 * cfg["title_fs"],
                r"island model $\cdot$ populations evolve in parallel",
                ha="center", va="center", fontsize=cfg["title_fs"], color=INK)

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    _dots(fig, ax, cfg, bullets)
    return fig, g


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig, g = build(CFG)
    path = OUT / "islands.png"
    fig.savefig(path, dpi=600)
    fig.savefig(path.with_name("islands_transparent.png"), dpi=600,
                transparent=True)
    plt.close(fig)
    print(f"{path.name}: {g['fig_w'] * 25.4:.0f} mm wide, entries {CFG['fs']} pt")
    for cfg, stem in ((CFG_TWO, "islands_two"), (CFG_TWO_BARE, "islands_two_bare")):
        fig, g = build(cfg)
        q = OUT / f"{stem}.png"
        fig.savefig(q, dpi=600)
        fig.savefig(q.with_name(f"{stem}_transparent.png"), dpi=600, transparent=True)
        plt.close(fig)
        print(f"{q.name}: {g['fig_w'] * 25.4:.0f} mm wide")
