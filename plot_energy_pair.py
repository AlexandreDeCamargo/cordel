import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['CMU Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'axes.unicode_minus': False,
})
from matplotlib.lines import Line2D
import numpy as np

from funsearch import nof_data
from funsearch import nof_plots

BLUE = '#1f77b4'
GOLD = '#e0a800'
RED = '#d62728'
MARKS = (('^', 9), ('o', 9))
BASIS = {'ccpvdz': 'cc-pVDZ', 'ccpvtz': 'cc-pVTZ', 'sto3g': 'STO-3G',
         'sto6g': 'STO-6G', '631g': '6-31G'}
MOL = {'H2': r'H$_2$', 'LiH': 'LiH', 'N2': r'N$_2$', 'Li2': r'Li$_2$',
       'H4_linear': r'linear H$_4$', 'H6_linear': r'linear H$_6$',
       'H4_2H2': r'(H$_2$)$_2$', 'H4_rectangular': r'rectangular H$_4$'}


def _title(st):
    mol = MOL.get(st['molecule'], st['molecule'].replace('_', ' '))
    return f"{mol}/{BASIS.get(st['basis'], st['basis'])}"


def _scan(run_dir, st):
    cache = os.path.join(run_dir, 'scan_cache.npz')
    key = json.dumps([st['molecule'], st['basis'], st['r_range'], st['n_geom'], st['rmin'],
                      st['rmax'], st['live_tol'], st.get('use_mom', True),
                      st.get('method', 'fci'), st.get('doci_orbitals', 'oo')], sort_keys=True)
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if str(z['key']) == key:
            ints = [{'e_nuc': float(a), 'h1': b, 'eri': c}
                    for a, b, c in zip(z['e_nuc'], z['h1'], z['eri'])]
            return z['n_data'], z['rdm2'], z['r_values'], z['e_fci'], ints
    out = nof_plots._stored_scan(st) if st.get('calc_dir') else nof_plots._runtime_scan(st)
    n_data, rdm2, r_values, e_fci, ints = out
    np.savez(cache, key=key, n_data=n_data, rdm2=rdm2, r_values=r_values, e_fci=e_fci,
             e_nuc=np.array([m['e_nuc'] for m in ints]),
             h1=np.array([m['h1'] for m in ints]), eri=np.array([m['eri'] for m in ints]))
    return out


def _curves(run_dir, iterations, snap):
    st = json.load(open(os.path.join(run_dir, 'nof_settings.json')))['systems'][0]
    rows = {r['iteration']: r for r in
            map(json.loads, open(sorted(glob.glob(os.path.join(run_dir, 'evaluations_*.jsonl')))[-1]))
            if r.get('score') is not None}
    n_data, rdm2, r_values, e_fci, ints = _scan(run_dir, st)
    kmat = nof_data.exchange_matrices(ints)
    features, _, _, pair_ids, ls, _ = nof_data._build_rows(n_data, rdm2, st['pairs'], kmat)
    everywhere = np.ones(len(features), dtype=bool)
    control = float(np.abs(nof_data.energies(ints, n_data, rdm2) - e_fci).max())
    out = []
    for it in iterations:
        r = rows[it]
        params = nof_plots._snap_params(r['params_opt']) if snap else r['params_opt']
        full = nof_plots._predict(r['func_str'], params, features, everywhere)
        bad = int(np.sum(~np.all(np.isfinite(full), axis=1)))
        e = nof_data.energies(ints, n_data, nof_data.functional_rdm2(n_data, full, pair_ids, ls))
        out.append((it, e, -float(r['score']), bad))
    return st, r_values, e_fci, out, control


def _plot(st, r_values, e_fci, curves, path, resid=True, legend_x=0.08,
          title=True, ycap=None, legend_loc='upper left', ytop=0.0):
    if resid:
        fig, (top, bot) = plt.subplots(2, 1, figsize=(3.3, 3.1), sharex=True,
                                       gridspec_kw={'height_ratios': [3, 1.3]})
    else:
        fig, top = plt.subplots(1, 1, figsize=(3.6, 2.4))
        bot = None
    _ref = os.environ.get('REFLABEL', 'FCI')
    top.plot(r_values, e_fci, '-', color=BLUE, lw=2.5, label=_ref, zorder=2)
    handles = [Line2D([], [], color=BLUE, lw=1.8, label=_ref)]
    for ((it, e, loss, bad), colour, (m, ms)) in zip(
            curves, (GOLD, RED)[-len(curves):], MARKS[-len(curves):]):
        top.plot(r_values, e, '--', color=colour, lw=2.0, dashes=(4, 2.2), zorder=3)
        handles.append(Line2D([], [], color=colour, lw=0, marker=m, ms=ms * 0.6, mfc='none', mew=1.3,
                              label=' '))
    allc = np.concatenate([e_fci] + [e for _, e, _, _ in curves])
    lo, hi = float(np.min(allc)), float(np.max(allc))
    if ycap is not None and len(curves) > 1:
        base = np.concatenate([e_fci, curves[-1][1]])
        b0, b1 = float(np.min(base)), float(np.max(base))
        m = ycap * (b1 - b0)
        lo, hi = max(lo, b0 - m), min(hi, b1 + m)
    pad = 0.10 * (hi - lo) if hi > lo else 0.1
    top.set_ylim(lo - pad, hi + pad + ytop * (hi - lo))
    top.set_ylabel('Energy (Hartree)', fontsize=9.0)
    if title:
        top.set_title(_title(st), fontsize=13.6, color='#222222', loc='left')
    if legend_loc == 'upper left':
        top.legend(handles=handles, fontsize=7.0, loc='upper left', frameon=True,
                   bbox_to_anchor=(legend_x, 1.0), handletextpad=0.3,
                   borderpad=0.4, labelspacing=0.35)
    else:
        top.legend(handles=handles, fontsize=7.0, loc=legend_loc, frameon=True,
                   handletextpad=0.3, borderpad=0.4, labelspacing=0.35)
    if bot is None:
        top.set_xlabel(u'R (Å)', fontsize=9.0)
    else:
        bot.plot(r_values, (curves[-1][1] - e_fci) * 1e3, '-', color=RED, lw=1.4)
        bot.axhline(0.0, color='0.5', lw=0.8)
        bot.set_ylabel(r'$E_{\rm pred} - E_{\rm %s}$ (mHa)' % _ref, fontsize=9.0)
        bot.set_xlabel(u'R (Å)', fontsize=9.0)
        bot.tick_params(labelsize=6.5)
    top.tick_params(labelsize=6.5)
    fig.tight_layout()
    if bot is None:
        b = top.get_position()
        mx = max(b.x0, 1.0 - b.x1)
        my = max(b.y0, 1.0 - b.y1)
        top.set_position([mx, my, 1.0 - 2.0 * mx, 1.0 - 2.0 * my])
    fig.savefig(path, dpi=int(os.environ.get('PESDPI', 500)))
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--iterations', type=int, nargs=2, required=True)
    ap.add_argument('--snap', action='store_true')
    ap.add_argument('--no-resid', action='store_true')
    ap.add_argument('-o', '--out', default=None)
    a = ap.parse_args()
    st, r_values, e_fci, curves, control = _curves(a.run_dir, a.iterations, a.snap)
    print(f'{_title(st)}: FCI 2-RDM rebuilds E_FCI to {control:.1e} Ha')
    for it, e, loss, bad in curves:
        note = f'  WARNING: {bad} non-finite rows fell back to the mean field' if bad else ''
        print(f'  iteration {it:3d}  loss {loss:.3e}  '
              f'max |E - E_FCI| {np.abs(e - e_fci).max() * 1e3:.3e} mHa{note}')
    out = a.out or os.path.join(a.run_dir, 'energy_pair.png')
    print('wrote', _plot(st, r_values, e_fci, curves, out, not a.no_resid))


if __name__ == '__main__':
    main()
