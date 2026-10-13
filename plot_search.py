import argparse
import ast
import json
import os
import re

import sympy

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from funsearch.nof_plots import _snap_params

BLUE = '#2A6D9E'
FILL = '#DCE8F4'
DOT = '#C6CACE'
GOLD = '#E0A020'
RED = '#CC3333'
INK = '#2E3338'
GREY = '#98A1A9'
LAB = ('J', 'K', 'L')


class _Fill(ast.NodeTransformer):
    def __init__(self, params, fmt):
        self.params, self.fmt = params, fmt

    def visit_Subscript(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == 'params':
            i = getattr(node.slice, 'value', None)
            if isinstance(i, int) and i < len(self.params):
                return ast.Name(id=self.fmt(self.params[i]))
        return self.generic_visit(node)


def _tidy(e):
    e = re.sub(r'\ba\b', 'n_p', e)
    e = re.sub(r'\bb\b', 'n_q', e)
    e = e.replace('np.', '')
    e = e.replace('+ -', '- ').replace(' ** ', '**').replace(' * ', '*')
    return re.sub(r'\s+', ' ', e).strip()


def _exprs(body, params, sig=6):
    fmt = (lambda v: f'{v:.{sig}g}')
    tree = ast.parse(body.strip())
    ret = next(n for n in ast.walk(tree) if isinstance(n, ast.Return))
    parts = ret.value.elts if isinstance(ret.value, ast.Tuple) else [ret.value]
    out = []
    for p in parts[:3]:
        node = _Fill(params, fmt).visit(ast.parse(ast.unparse(p), mode='eval'))
        out.append(_tidy(ast.unparse(node)))
    return out + [''] * (3 - len(out))


def _simplify(e):
    if not e:
        return e
    try:
        out = sympy.sstr(sympy.simplify(sympy.sympify(e.replace('sqrt', 'sqrt'))))
    except Exception:
        return e
    return out.replace(' ', '')


def _rows(run_dir):
    path = next(f for f in sorted(os.listdir(run_dir)) if f.endswith('.jsonl'))
    rows = []
    for line in open(os.path.join(run_dir, path)):
        r = json.loads(line)
        if r.get('score') is None or not np.isfinite(r['score']):
            continue
        rows.append(r)
    return rows


def _panel(ax, blocks, fs):
    ax.axis('off')
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    T = ax.transAxes
    y = 0.99
    for glyph, colour, rows, tint in blocks:
        if glyph:
            ax.plot([0.022], [y - 0.015], glyph, color=colour, markersize=8,
                    markerfacecolor='none', markeredgewidth=2.0, transform=T,
                    clip_on=False)
        else:
            ax.text(0.0, y, 'after cleaning', fontsize=fs + 0.5, color=GREY,
                    va='center', transform=T)
        y -= 0.098
        for name, e in zip(LAB, rows):
            ax.text(0.014, y, f'$\\it{{{name}}}$', fontsize=fs + 1.0, color=GREY,
                    va='center', transform=T)
            ax.text(0.075, y, e, fontsize=fs, color=tint, va='center',
                    family='monospace', transform=T)
            y -= 0.078
        y -= 0.048


def build(run_dir, pick, ref=None, sig=6, fs=7.0):
    rows = _rows(run_dir)
    it = np.array([r['iteration'] for r in rows])
    loss = np.abs(np.array([r['score'] for r in rows], dtype=float))
    order = np.argsort(it)
    it, loss, rows = it[order], loss[order], [rows[i] for i in order]
    best = np.minimum.accumulate(loss)
    by_iter = {r['iteration']: r for r in rows}
    ref = ref if ref is not None else int(it[int(np.argmin(loss))])

    def block(i, colour):
        r = by_iter[i]
        return _exprs(r['body'], r['params_opt'], sig), colour

    pick_e, _ = block(pick, INK)
    ref_e, _ = block(ref, INK)
    clean = [_simplify(e) for e in _exprs(
        by_iter[ref]['body'],
        _snap_params(np.asarray(by_iter[ref]['params_opt'], float)), 4)]
    widest = max(len(e) for e in pick_e + ref_e + clean)
    panel_in = 0.062 * fs * widest / 7.0 + 0.55

    fig = plt.figure(figsize=(5.6 + panel_in, 3.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[5.6, panel_in], wspace=0.04,
                          left=0.085, right=0.995, top=0.97, bottom=0.13)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_yscale('log')
    lo, hi = loss.min(), loss.max()
    floor_ = 10 ** np.floor(np.log10(lo))
    ax.set_ylim(floor_, hi * 2.0)
    ax.scatter(it, loss, s=9, color=DOT, edgecolors='none', zorder=2)
    ax.fill_between(it, floor_, best, color=FILL, zorder=1, step='post')
    ax.step(it, best, where='post', color=BLUE, linewidth=1.8, zorder=3)
    for i, glyph, colour in ((pick, '^', GOLD), (ref, 'o', RED)):
        ax.plot(i, best[np.searchsorted(it, i)], glyph, color=colour,
                markersize=10, markerfacecolor='none', markeredgewidth=2.2, zorder=5)
    ax.set_xlim(-0.02 * it.max(), it.max() * 1.02)
    ax.set_xlabel('candidates evaluated', fontsize=10, color=INK)
    ax.set_ylabel('relative error', fontsize=10, color=INK)
    ax.grid(True, axis='y', alpha=0.25, linewidth=0.7)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=9, colors=INK)

    _panel(fig.add_subplot(gs[0, 1]),
           [('^', GOLD, pick_e, INK), ('o', RED, ref_e, INK),
            (None, None, clean, BLUE)], fs)
    return fig, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('iteration', type=int)
    ap.add_argument('--ref', type=int, default=None)
    ap.add_argument('--sig', type=int, default=6)
    ap.add_argument('--fs', type=float, default=7.0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    fig, ref = build(a.run_dir, a.iteration, a.ref, a.sig, a.fs)
    out = a.out or os.path.join(a.run_dir, 'paper plot',
                                f'search_iter{a.iteration:02d}_mpl.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print(f'{out}  (triangle iter {a.iteration}, circle iter {ref})')


if __name__ == '__main__':
    main()
