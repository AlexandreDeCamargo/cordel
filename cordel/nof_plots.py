import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from cordel import nof_data
from cordel import nof_scf

RED = 'red'
BLUE = 'tab:blue'
GRAY = '0.6'
BLOCKS = (('J', r'$\Delta_J = \Delta_{pp,qq}$'), ('K', r'$\Delta_K = \Delta_{pq,qp}$'),
          ('L', r'$|\Delta_L| = |\Delta_{pq,pq}|$'))
SIGNED_L = r'$\Delta_L = \Delta_{pq,pq}$'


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


def _snap_params(params, tol=5e-3, max_denominator=4):
    from fractions import Fraction
    out = []
    for v in params:
        f = float(Fraction(float(v)).limit_denominator(max_denominator))
        out.append(f if abs(f - float(v)) <= tol else float(v))
    return out


def _predict(func_str, params, features, live):
    law = _compile(func_str)
    inputs = [features[:, k] for k in range(law.__code__.co_argcount - 1)]
    with np.errstate(all='ignore'):
        out = law(*inputs, np.asarray(params, dtype=np.float64))
        pred = np.column_stack([np.asarray(v, dtype=np.float64) * np.ones(len(features)) for v in out])
    pred[~live] = np.nan
    return pred


def _plot_trajectory(rows, label, path):
    loss = np.maximum(np.array([-r['score'] for r in rows]), np.finfo(float).tiny)
    x = np.array([r['iteration'] for r in rows])
    finite = np.isfinite(loss)
    if not finite.any():
        raise ValueError('every candidate was rejected; nothing to plot')
    ok = finite & (loss <= loss[finite].min() * 1e12)
    cummin = np.minimum.accumulate(np.where(ok, loss, np.inf))
    bi = int(np.argmin(np.where(ok, loss, np.inf)))
    ymin = max(loss[ok].min() * 0.2, 1e-16)
    ymax = max(np.percentile(loss[ok], 95) * 3.0, ymin * 1e3)
    cummin = np.where(np.isfinite(cummin), cummin, ymax)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x[ok], loss[ok], s=18, c=GRAY, alpha=0.5, edgecolors='none', label='candidate forms')
    if not ok.all():
        ax.scatter(x[~ok], np.full(int((~ok).sum()), ymax), s=20, marker='x', c=RED,
                   alpha=0.45, linewidths=1.0, label=f'rejected or off-scale ({int((~ok).sum())})')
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


def _plot_element(k, p, q, r_values, target, best, start, fitted, tol, label, path,
                  note=None, ref='FCI'):
    name = SIGNED_L if note and k == 2 else BLOCKS[k][1]
    err = float(np.nanmax(np.abs(best - target)))
    window = '' if fitted.all() else (f'; fitted at {int(fitted.sum())} of '
                                      f'{len(r_values)} geometries')
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(r_values, start, '--', color=GRAY, lw=1.5, label='starting function (fitted)')
    ax.plot(r_values, best, '-', color=RED, lw=2, label='discovered functional')
    ax.plot(r_values, target, 'o', mfc='none', mec='black', ms=5, mew=0.8, label=ref)
    ax.set_title(f'{label}: {name} for orbitals (p, q) = ({p}, {q})\n'
                 + (f'{note}\n' if note else '')
                 + f'max |discovered - {ref}| = {err:.1e}{window}', fontsize=11)
    ax.set_xlabel('R (Å)', fontsize=12)
    ax.set_ylabel(f'{name}  (pair-normalized)', fontsize=12)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=9, loc='best')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_energy(r_values, e_fci, e_best, e_start, e_limit, label, path, ref='FCI',
                 limit_label=None, title=None):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                      gridspec_kw={'height_ratios': [3, 2]})
    top.plot(r_values, e_start, '--', color=GRAY, lw=1.5, label='starting function (fitted)')
    if e_limit is not None:
        top.plot(r_values, e_limit, ':', color='black', lw=1.5, label=limit_label)
    top.plot(r_values, e_best, '-', color=RED, lw=2, label='discovered functional')
    top.plot(r_values, e_fci, 'o', mfc='none', mec='black', ms=5, mew=1, label=ref)
    lo, hi = float(np.min(e_fci)), float(np.max(e_fci))
    pad = 0.25 * (hi - lo) if hi > lo else 0.1
    top.set_ylim(lo - pad, hi + pad)
    top.set_ylabel('E (Ha)')
    top.legend(fontsize=9, loc='best')
    top.grid(True, alpha=0.2)
    top.set_title(title or label, fontsize=11)
    floor = 1e-12
    bottom.semilogy(r_values, np.maximum(np.abs(e_start - e_fci) * 1e3, floor), '--', color=GRAY,
                    lw=1.5, label='starting function')
    if e_limit is not None:
        bottom.semilogy(r_values, np.maximum(np.abs(e_limit - e_fci) * 1e3, floor), ':',
                        color='black', lw=1.5, label=limit_label)
    bottom.semilogy(r_values, np.maximum(np.abs(e_best - e_fci) * 1e3, floor), '-', color=RED, lw=2,
                    label='discovered functional')
    bottom.axhline(1.6, color='black', lw=0.8, ls=':', label='chemical accuracy (1.6 mHa)')
    bottom.legend(fontsize=8, loc='best')
    bottom.set_xlabel('R (Å)')
    bottom.set_ylabel(f'|E - E_{ref}| (mHa)')
    bottom.grid(True, which='both', alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _window(r_values, st):
    keep = np.ones(len(r_values), dtype=bool)
    if st['rmin'] is not None:
        keep &= r_values >= st['rmin']
    if st['rmax'] is not None:
        keep &= r_values <= st['rmax']
    return keep


def _runtime_scan(st):
    grid = np.linspace(st['r_range'][0], st['r_range'][1], st['n_geom'])
    n_data, rdm2, _, r_values, e_fci, _, ints = nof_scf.compute_scan(
        molecule=st['molecule'], basis=st['basis'], r_values=grid[_window(grid, st)],
        use_mom=st.get('use_mom', True), verbose=False, with_integrals=True,
        live_tol=st['live_tol'], method=st.get('method', 'fci'),
        doci_orbitals=st.get('doci_orbitals', 'oo'))
    return n_data, rdm2, r_values, e_fci, ints


def _stored_scan(st):
    n_data, rdm2, _, r_values, dirs = nof_data._load_scan(st['calc_dir'])
    keep = _window(r_values, st)
    ints, e_fci = nof_data.stored_integrals([d for d, k in zip(dirs, keep) if k], st['basis'])
    return n_data[keep], rdm2[keep], r_values[keep], e_fci, ints


def _predict_scalar(func_str, params, features, live):
    law = _compile(func_str)
    inputs = [features[:, k] for k in range(law.__code__.co_argcount - 1)]
    with np.errstate(all='ignore'):
        out = np.asarray(law(*inputs, np.asarray(params, dtype=np.float64)),
                         dtype=np.float64) * np.ones(len(features))
    out = np.where(np.isfinite(out), out, np.nan)
    out[~live] = np.nan
    return out


def _plot_quad_element(key, r_values, target, best, start, fitted, tol, label, path,
                       ref='FCI'):
    err = float(np.nanmax(np.abs(best - target)))
    window = '' if fitted.all() else (f'; fitted at {int(fitted.sum())} of '
                                      f'{len(r_values)} geometries')
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(r_values, start, '--', color=GRAY, lw=1.5, label='starting function (fitted)')
    ax.plot(r_values, best, '-', color=RED, lw=2, label='discovered law')
    ax.plot(r_values, target, 'o', mfc='none', mec='black', ms=5, mew=0.8, label=ref)
    ax.set_title(f'{label}: four-index element {key}\n'
                 f'max |discovered - {ref}| = {err:.1e}{window}', fontsize=11)
    ax.set_xlabel('R (Å)', fontsize=12)
    ax.set_ylabel(r'$\Delta_{pqrs} = \Gamma_{pqrs} / 2$  (pair-normalized)', fontsize=12)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=9, loc='best')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_quad_system(st, best, start, out_dir):
    ref = st.get('method', 'fci').upper()
    label = f"{st['molecule']}/{st['basis']}"
    if st.get('calc_dir'):
        n_data, rdm2, r_values, e_fci, ints = _stored_scan(st)
    else:
        n_data, rdm2, r_values, e_fci, ints = _runtime_scan(st)
    feats, targets, integral, ids = nof_data._quad_rows(n_data, rdm2, st['pairs'], ints)
    live = np.prod(np.maximum(feats[:, :4], 0.0), axis=1) ** 0.25 > st['live_tol']
    everywhere = np.ones(len(feats), dtype=bool)
    pred_best = _predict_scalar(best['func_str'], best['params_opt'], feats, live)
    pred_start = _predict_scalar(start['func_str'], start['params_opt'], feats, live)
    full_best = _predict_scalar(best['func_str'], best['params_opt'], feats, everywhere)
    full_start = _predict_scalar(start['func_str'], start['params_opt'], feats, everywhere)
    ngeo, norb = n_data.shape
    folder = os.path.join(out_dir, 'four_index')
    os.makedirs(folder, exist_ok=True)
    paths = [folder]
    for k in range(len(ids) // ngeo):
        sl = slice(k * ngeo, (k + 1) * ngeo)
        raw = int(ids[k * ngeo])
        key = tuple(reversed([(raw // norb ** i) % norb for i in range(4)]))
        _plot_quad_element(key, r_values, targets[sl], pred_best[sl], pred_start[sl],
                           live[sl], st['live_tol'], label,
                           os.path.join(folder, 'quad_' + '_'.join(str(x) for x in key) + '.png'))
    e_base = nof_data.energies(ints, n_data, nof_data.quad_base_rdm2(rdm2))
    geo = np.tile(np.arange(ngeo), len(ids) // ngeo)
    energy = lambda p: e_base + np.bincount(geo, weights=4.0 * np.nan_to_num(p) * integral,
                                            minlength=ngeo)
    e_best, e_start = energy(full_best), energy(full_start)
    print(f'  {label} four-index elements carry {np.abs(e_base - e_fci).max() * 1e3:.1f} mHa '
          f'at worst; with the discovered law max |E - E_{ref}| = '
          f'{np.abs(e_best - e_fci).max() * 1e3:.2e} mHa, mean '
          f'{np.abs(e_best - e_fci).mean() * 1e3:.2e} mHa')
    paths.append(_plot_energy(
        r_values, e_fci, e_best, e_start, e_base, label,
        os.path.join(out_dir, 'energy_vs_R.png'),
        limit_label='four-index elements set to zero',
        title=f'{label}: energy with the {ref} 2-RDM except the four-index elements between\n'
              'two pairs, which come from the discovered law'))
    return paths


def plot_run(run_dir):
    rows, st = _load_run(run_dir)
    systems = st.get('systems', [st])
    label = f"{'+'.join(s['molecule'] for s in systems)}/{systems[0]['basis']}"
    paths = [_plot_trajectory(rows, label, os.path.join(run_dir, 'search_trajectory.png'))]
    best, start = max(rows, key=lambda r: r['score']), rows[0]
    snapped = _snap_params(best['params_opt'])
    if snapped != list(map(float, best['params_opt'])):
        print('  cleaned constants: %s  ->  %s'
              % ([round(float(v), 6) for v in best['params_opt']], snapped))
        best = dict(best, params_opt=snapped)
    for s in systems:
        out_dir = run_dir if len(systems) == 1 else os.path.join(run_dir, s['molecule'])
        plot = (_plot_beyond_system if s.get('beyond') else
                _plot_quad_system if s.get('quad') else _plot_system)
        paths.extend(plot(s, best, start, out_dir))
    return paths


def _plot_beyond_system(st, best, start, out_dir):
    label = f"{st['molecule']}/{st['basis']}"
    ref = st.get('method', 'fci').upper()
    if st.get('calc_dir'):
        n_data, rdm2, r_values, e_fci, ints = _stored_scan(st)
    else:
        n_data, rdm2, r_values, e_fci, ints = _runtime_scan(st)
    pairs = nof_data._mi_pairing(n_data, nof_data._load_scan(st['calc_dir'])[2]) \
        if st.get('calc_dir') else st['pairs']
    feats, targets, weight, fam, geo = nof_data._beyond_rows(n_data, rdm2, pairs, ints)
    e_base = nof_data.energies(ints, n_data, nof_data.functional_rdm2(
        n_data, np.zeros((0, 3)), np.zeros(0, dtype=int), np.zeros(0)))

    def law(rec):
        f = _compile(rec['func_str'])
        with np.errstate(all='ignore'):
            out = f(*[feats[:, k] for k in range(feats.shape[1])],
                    np.asarray(rec['params_opt'], dtype=np.float64))
        v = np.asarray(out, dtype=np.float64) * np.ones(len(feats))
        return np.where(np.isfinite(v), v, 0.0)

    def energy(pred, mask=None):
        w = weight if mask is None else weight * mask
        return e_base + np.bincount(geo, weights=pred * w, minlength=len(e_fci))

    pb, ps = law(best), law(start)
    e_full, e_jkl = energy(pb), energy(pb, (fam < 3).astype(float))
    e_start = energy(ps)
    print('  %s max |E - E_%s|: J/K/L channels only %.2e mHa, all four channels %.2e mHa'
          % (label, ref, np.abs(e_jkl - e_fci).max() * 1e3,
             np.abs(e_full - e_fci).max() * 1e3))
    exact = e_base + np.bincount(geo, weights=targets * weight, minlength=len(e_fci))
    print('  %s floor with every channel exact: %.2e mHa'
          % (label, np.abs(exact - e_fci).max() * 1e3))
    return [_plot_energy(r_values, e_fci, e_full, e_start, e_jkl, label,
                         os.path.join(out_dir, 'energy_vs_R.png'), ref=ref,
                         limit_label='J/K/L channels only')]


def _plot_system(st, best, start, out_dir):
    label = f"{st['molecule']}/{st['basis']}"
    ref = st.get('method', 'fci').upper()
    if st.get('calc_dir'):
        n_data, rdm2, r_values, e_fci, ints = _stored_scan(st)
    else:
        n_data, rdm2, r_values, e_fci, ints = _runtime_scan(st)

    kmat = nof_data.exchange_matrices(ints)
    features, _, targets, pair_ids, ls, _ = nof_data._build_rows(n_data, rdm2, st['pairs'], kmat)
    tf = st.get('target_floor')
    if tf is not None:
        ng = n_data.shape[0]
        mag = np.abs(targets).max(axis=1)
        keep = np.concatenate([
            np.full(ng, mag[k * ng:(k + 1) * ng].max() > tf)
            for k in range(len(pair_ids) // ng)])
        features, targets = features[keep], targets[keep]
        pair_ids, ls = pair_ids[keep], ls[keep]
    targets = targets.copy()
    targets[:, 2] *= ls
    n_same = len(features)
    if st.get('inter'):
        x_feats, x_targets, x_ids = nof_data._inter_rows(n_data, rdm2, st['pairs'], kmat)
        features = np.vstack([np.column_stack([features, np.ones(n_same)]),
                              np.column_stack([x_feats, np.zeros(len(x_feats))])])
        targets = np.vstack([targets, x_targets])
        pair_ids = np.concatenate([pair_ids, x_ids])
        ls = np.concatenate([ls, np.ones(len(x_ids))])
    live = np.sqrt(np.maximum(features[:, 0] * features[:, 1], 0.0)) > st['live_tol']
    pred_best = _predict(best['func_str'], best['params_opt'], features, live)
    pred_start = _predict(start['func_str'], start['params_opt'], features, live)
    everywhere = np.ones(len(features), dtype=bool)
    full_best = _predict(best['func_str'], best['params_opt'], features, everywhere)
    full_start = _predict(start['func_str'], start['params_opt'], features, everywhere)
    ngeo, norb = n_data.shape
    npair = len(pair_ids) // ngeo
    width = len(str(norb - 1))
    folders = [os.path.join(out_dir, f'cumulant_{letter}') for letter, _ in BLOCKS]
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
    shown = 0
    for j in range(npair):
        sl = slice(j * ngeo, (j + 1) * ngeo)
        if not live[sl].any():
            continue
        shown += 1
        p, q = divmod(int(pair_ids[j * ngeo]), norb)
        note = (None if j * ngeo < n_same
                else 'orbitals of different pairs: fitted through the energy, not to '
                     f'{ref}')
        for k, (letter, _) in enumerate(BLOCKS):
            _plot_element(k, p, q, r_values, targets[sl, k], pred_best[sl, k], pred_start[sl, k],
                          live[sl], st['live_tol'], label,
                          os.path.join(folders[k], f'{letter}_{p:0{width}d}_{q:0{width}d}.png'),
                          note=note, ref=ref)
    print(f'  {label} element plots: {shown} of {npair} orbital pairs, the rest never pass '
          f'the live threshold and were not fitted')
    paths = list(folders)

    e_check = nof_data.energies(ints, n_data, rdm2)
    e_best = nof_data.energies(
        ints, n_data, nof_data.functional_rdm2(n_data, full_best, pair_ids, ls))
    e_start = nof_data.energies(
        ints, n_data, nof_data.functional_rdm2(n_data, full_start, pair_ids, ls))
    e_limit = nof_data.energies(ints, n_data, nof_data.functional_rdm2(
        n_data, targets[:n_same], pair_ids[:n_same], ls[:n_same]))
    bad = int(np.sum(~np.all(np.isfinite(full_best), axis=1)))
    if bad:
        print(f'  WARNING: the discovered functional is not finite on {bad} rows; they keep '
              'the mean field in the energy')
    control = float(np.abs(e_check - e_fci).max())
    print(f'  {label} energy check: {ref} 2-RDM reproduces E_{ref} to {control:.1e} Ha')
    if control > 1e-6:
        print(f'  WARNING: the rebuilt {ref} energy disagrees with E_{ref}; the energy '
              'plot is not trustworthy')
    print(f'  max |E - E_{ref}| of the functional prediction: discovered '
          f'{np.abs(e_best - e_fci).max() * 1e3:.2e} mHa, starting '
          f'{np.abs(e_start - e_fci).max() * 1e3:.2e} mHa, exact intra-pair J/K/L '
          f'{np.abs(e_limit - e_fci).max() * 1e3:.2e} mHa')
    paths.append(_plot_energy(r_values, e_fci, e_best, e_start, None, label,
                              os.path.join(out_dir, 'energy_vs_R.png'), ref=ref))
    return paths


if __name__ == '__main__':
    for path in plot_run(sys.argv[1]):
        print(path)
