import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from funsearch import nof_data
from funsearch import nof_scf

RED = 'red'
BLUE = 'tab:blue'
GRAY = '0.6'
BLOCKS = (('J', r'$\Delta_J = \Delta_{pp,qq}$'), ('K', r'$\Delta_K = \Delta_{pq,qp}$'),
          ('L', r'$|\Delta_L| = |\Delta_{pq,pq}|$'))


def _load_run(run_dir):
    logs = sorted(glob.glob(os.path.join(run_dir, 'evaluations_*.jsonl')))
    if not logs:
        raise FileNotFoundError(f'no evaluations_*.jsonl in {run_dir}')
    with open(logs[-1]) as f:
        rows = [json.loads(line) for line in f]
    rows = sorted((r for r in rows if r.get('score') is not None), key=lambda r: r['iteration'])
    with open(os.path.join(run_dir, 'nof_settings.json')) as f:
        settings = json.load(f)
    return rows, settings


def _compile(func_str):
    namespace = {'np': np}
    exec(func_str, namespace)
    return namespace[func_str.split('def ', 1)[1].split('(', 1)[0].strip()]


def _predict(func_str, params, features, live):
    law = _compile(func_str)
    with np.errstate(all='ignore'):
        out = law(features[:, 0], features[:, 1], np.asarray(params, dtype=np.float64))
        pred = np.column_stack([np.asarray(v, dtype=np.float64) * np.ones(len(features)) for v in out])
    pred[~live] = np.nan
    return pred


def _rebuild(rdm2, n_data, pred, pair_ids, ls):
    ngeo, norb = n_data.shape
    g0 = nof_data._hf_rdm2(n_data)
    out = rdm2.copy()
    for k in range(len(pair_ids) // ngeo):
        p, q = divmod(int(pair_ids[k * ngeo]), norb)
        sl = slice(k * ngeo, (k + 1) * ngeo)
        ok = np.all(np.isfinite(pred[sl]), axis=1)
        dj, dk, dl = pred[sl, 0], pred[sl, 1], pred[sl, 2] * ls[sl]
        for x, y in ((p, q), (q, p)):
            out[ok, x, x, y, y] = g0[ok, x, x, y, y] + 2.0 * dj[ok]
            out[ok, x, y, y, x] = g0[ok, x, y, y, x] + 2.0 * dk[ok]
            out[ok, x, y, x, y] = g0[ok, x, y, x, y] + 2.0 * dl[ok]
    return out


def _energies(ints, n_data, rdm2):
    return np.array([
        m['e_nuc'] + float(np.diag(m['h1']) @ n) + 0.5 * float(np.einsum('pqrs,pqrs', m['eri'], g))
        for m, n, g in zip(ints, n_data, rdm2)])


def _plot_trajectory(rows, label, path):
    loss = np.maximum(np.array([-r['score'] for r in rows]), np.finfo(float).tiny)
    x = np.array([r['iteration'] for r in rows])
    cummin = np.minimum.accumulate(loss)
    bi = int(np.argmin(loss))
    ymin = max(loss.min() * 0.2, 1e-16)
    ymax = max(np.percentile(loss, 95) * 3.0, ymin * 1e3)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, loss, s=18, c=GRAY, alpha=0.5, edgecolors='none', label='candidate forms')
    ax.fill_between(x, cummin, ymin, step='post', color=BLUE, alpha=0.18, label='cumulative-min error')
    ax.step(x, cummin, where='post', color=BLUE, lw=1.5)
    ax.scatter([x[bi]], [loss[bi]], s=170, facecolors='none', edgecolors=RED, linewidths=2.0,
               zorder=5, label='best form')
    ax.set_yscale('log')
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel('Number of mutations (evaluated candidates)')
    ax.set_ylabel('error  (mean relative L1 + penalty)')
    ax.set_title(f'{label} search  -  best {loss[bi]:.1e} @ {x[bi]} muts', fontsize=10)
    ax.grid(True, which='both', alpha=0.2)
    ax.legend(fontsize=9, loc='center right', framealpha=0.95)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_cumulant(k, r_values, targets, best, start, npair, label, path):
    ngeo = len(r_values)
    single = npair == 1
    name = BLOCKS[k][1]
    fig, ax = plt.subplots(figsize=(8, 6))
    for j in range(npair):
        sl = slice(j * ngeo, (j + 1) * ngeo)
        first = j == 0
        if single:
            ax.plot(r_values, start[sl, k], '--', color=GRAY, lw=1.5,
                    label='starting function (fitted)')
        ax.plot(r_values, best[sl, k], '-', color=RED, lw=2 if single else 1.2,
                label='discovered functional' if first else None)
        ax.plot(r_values, targets[sl, k], 'o', mfc='none', mec='black',
                ms=5 if single else 3, mew=0.8, label='FCI' if first else None)
    pairs_note = '' if single else f'  ({npair} orbital pairs overlaid)'
    ax.set_title(f'{label}: {name} vs FCI{pairs_note}', fontsize=11)
    ax.set_xlabel('R (Å)', fontsize=12)
    ax.set_ylabel(f'{name}  (pair-normalized)', fontsize=12)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=9, loc='best')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_energy(r_values, e_fci, e_best, e_start, label, path):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                      gridspec_kw={'height_ratios': [3, 2]})
    top.plot(r_values, e_start, '--', color=GRAY, lw=1.5, label='starting function (fitted)')
    top.plot(r_values, e_best, '-', color=RED, lw=2, label='discovered functional')
    top.plot(r_values, e_fci, 'o', mfc='none', mec='black', ms=5, mew=1, label='FCI')
    top.set_ylabel('E (Ha)')
    top.legend(fontsize=9, loc='best')
    top.grid(True, alpha=0.2)
    top.set_title(f'{label}: energy of the FCI 2-RDM with its intra-subspace J/K/L blocks\n'
                  'replaced by the functional (all other elements from FCI)', fontsize=10)
    floor = 1e-12
    bottom.semilogy(r_values, np.maximum(np.abs(e_start - e_fci) * 1e3, floor), '--', color=GRAY,
                    lw=1.5, label='starting function')
    bottom.semilogy(r_values, np.maximum(np.abs(e_best - e_fci) * 1e3, floor), '-', color=RED, lw=2,
                    label='discovered functional')
    bottom.axhline(1.6, color='black', lw=0.8, ls=':', label='chemical accuracy (1.6 mHa)')
    bottom.legend(fontsize=8, loc='best')
    bottom.set_xlabel('R (Å)')
    bottom.set_ylabel('|E - E_FCI| (mHa)')
    bottom.grid(True, which='both', alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_run(run_dir):
    rows, st = _load_run(run_dir)
    label = f"{st['molecule']}/{st['basis']}"
    paths = [_plot_trajectory(rows, label, os.path.join(run_dir, 'search_trajectory.png'))]
    if st.get('calc_dir'):
        print('  cumulant and energy plots need the runtime FCI scan; skipped for a --nof-data-dir run')
        return paths

    grid = np.linspace(st['r_range'][0], st['r_range'][1], st['n_geom'])
    keep = np.ones(len(grid), dtype=bool)
    if st['rmin'] is not None:
        keep &= grid >= st['rmin']
    if st['rmax'] is not None:
        keep &= grid <= st['rmax']
    n_data, rdm2, _, r_values, e_fci, _, ints = nof_scf.compute_scan(
        molecule=st['molecule'], basis=st['basis'], r_values=grid[keep],
        use_mom=st.get('use_mom', True), verbose=False, with_integrals=True)

    features, _, targets, pair_ids, ls, _ = nof_data._build_rows(n_data, rdm2, st['pairs'])
    targets = targets.copy()
    targets[:, 2] *= ls
    live = np.sqrt(np.maximum(features[:, 0] * features[:, 1], 0.0)) > st['live_tol']
    best, start = max(rows, key=lambda r: r['score']), rows[0]
    pred_best = _predict(best['func_str'], best['params_opt'], features, live)
    pred_start = _predict(start['func_str'], start['params_opt'], features, live)
    npair = len(pair_ids) // len(r_values)
    for k, (letter, _) in enumerate(BLOCKS):
        paths.append(_plot_cumulant(k, r_values, targets, pred_best, pred_start, npair, label,
                                    os.path.join(run_dir, f'cumulant_{letter}_vs_R.png')))

    e_check = _energies(ints, n_data, rdm2)
    e_best = _energies(ints, n_data, _rebuild(rdm2, n_data, pred_best, pair_ids, ls))
    e_start = _energies(ints, n_data, _rebuild(rdm2, n_data, pred_start, pair_ids, ls))
    control = float(np.abs(e_check - e_fci).max())
    print(f'  energy check: FCI 2-RDM reproduces E_FCI to {control:.1e} Ha')
    if control > 1e-6:
        print('  WARNING: the rebuilt FCI energy disagrees with E_FCI; the energy plot is not trustworthy')
    print(f'  max |E - E_FCI|: discovered {np.abs(e_best - e_fci).max() * 1e3:.2e} mHa, '
          f'starting {np.abs(e_start - e_fci).max() * 1e3:.2e} mHa')
    paths.append(_plot_energy(r_values, e_fci, e_best, e_start, label,
                              os.path.join(run_dir, 'energy_vs_R.png')))
    return paths


if __name__ == '__main__':
    for path in plot_run(sys.argv[1]):
        print(path)
