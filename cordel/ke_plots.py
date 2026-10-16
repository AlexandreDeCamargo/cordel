import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from cordel import search as search_lib

RED = 'red'
BLUE = 'tab:blue'
GRAY = '0.6'
BLACK = 'black'


def _spec_namespace(enhancement):
    name = 'ke_spec_ef_1d.py' if enhancement else 'ke_spec_1d.py'
    path = os.path.join(os.path.dirname(search_lib.__file__), name)
    with open(path) as handle:
        src = re.sub(r'^@cordel\.\w+\n', '', handle.read(), flags=re.M)
    namespace = {}
    exec(compile(src, name, 'exec'), namespace)
    return namespace


def _compile(func_str, base=None):
    namespace = dict(base) if base else {}
    namespace['np'] = np
    exec(func_str, namespace)
    return namespace[func_str.split('def ', 1)[1].split('(', 1)[0].strip()]


def _load_run(run_dir):
    logs = sorted(glob.glob(os.path.join(run_dir, 'evaluations_*.jsonl')))
    if not logs:
        raise FileNotFoundError(f'no evaluations_*.jsonl in {run_dir}')
    rows = [json.loads(line) for line in open(logs[-1])]
    with open(os.path.join(run_dir, 'ke_settings.json')) as handle:
        settings = json.load(handle)
    return rows, settings


TF_PREFACTOR = np.pi ** 2 / 6.0
FLOOR = 1e-10


def _reduced(n, dn, d2n):
    a = np.maximum(n, FLOOR)
    return (dn / a ** 2, d2n / a ** 3,
            a * d2n / np.where(np.abs(dn) < FLOOR, FLOOR, dn ** 2))


def _make_func(func_str, params, enhancement=False):
    law = _compile(func_str, _spec_namespace(enhancement))
    p = np.asarray(params, dtype=np.float64)
    if not enhancement:
        return lambda a, b, c: np.asarray(law(a, b, c, p), dtype=np.float64)

    def wrapped(n, dn, d2n):
        s, q, k = _reduced(n, dn, d2n)
        f = np.asarray(law(s, q, k, p), dtype=np.float64) * np.ones_like(n)
        return TF_PREFACTOR * n ** 3 * f
    return wrapped


def _energies(func, data):
    dx = float(data['dx'])
    out = []
    for n, dn, d2n in zip(data['densities'], data['grads'], data['laps']):
        t = func(n, dn, d2n) * np.ones_like(n)
        out.append(float(np.sum(t[:-1] + t[1:]) * 0.5 * dx))
    return np.asarray(out)


def _vw(n, dn, d2n):
    return 0.125 * dn ** 2 / np.maximum(n, 1e-10)


def plot_trajectory(rows, path):
    scored = [r for r in rows if r.get('score') is not None]
    loss = np.maximum(np.array([-r['score'] for r in scored]), np.finfo(float).tiny)
    x = np.array([r['iteration'] for r in scored])
    ok = np.isfinite(loss)
    if not ok.any():
        raise ValueError('every candidate was rejected; nothing to plot')
    cummin = np.minimum.accumulate(np.where(ok, loss, np.inf))
    ymin = max(loss[ok].min() * 0.2, 1e-16)
    ymax = max(np.percentile(loss[ok], 95) * 3.0, ymin * 1e3)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(x, cummin, ymin, step='post', color=BLUE, alpha=0.18,
                    label='cumulative-best error')
    ax.step(x, cummin, where='post', color=BLUE, lw=1.5)
    ax.scatter(x[ok], loss[ok], s=14, color=RED, alpha=0.6, label='candidate')
    ax.axhline(loss[0], color=GRAY, ls='--', lw=1.5, label='seed (Thomas-Fermi)')
    ax.set_yscale('log')
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel('iteration')
    ax.set_ylabel('error  |score|  (Ha)')
    ax.set_title('search trajectory')
    ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_parity(data, seed_func, best_func, path, n_electrons):
    t_ref = np.asarray(data['T_ref'])
    e_seed = _energies(seed_func, data)
    e_best = _energies(best_func, data)
    lo = min(t_ref.min(), e_seed.min(), e_best.min())
    hi = max(t_ref.max(), e_seed.max(), e_best.max())
    pad = 0.05 * (hi - lo)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], '-', color=BLACK, lw=1.0)
    ax.scatter(t_ref, e_seed, s=34, facecolors='none', edgecolors=GRAY, lw=1.4,
               label=f'seed (Thomas-Fermi)   MAE {np.mean(np.abs(e_seed - t_ref)):.4f} Ha')
    ax.scatter(t_ref, e_best, s=34, color=RED, alpha=0.8,
               label=f'discovered   MAE {np.mean(np.abs(e_best - t_ref)):.4f} Ha')
    if n_electrons == 1:
        e_vw = _energies(_vw, data)
        ax.scatter(t_ref, e_vw, s=34, marker='x', color=BLUE, lw=1.4,
                   label=f'von Weizsacker 1/8   MAE {np.mean(np.abs(e_vw - t_ref)):.4f} Ha')
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel('exact  T  (Ha)')
    ax.set_ylabel('predicted  T  (Ha)')
    ax.set_title(f'kinetic energy, N = {n_electrons}')
    ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_integrand(data, seed_func, best_func, path, n_electrons, n_show=3):
    dx = float(data['dx'])
    x = np.linspace(dx, 1.0 - dx, int(data['n_grid']))
    idx = np.linspace(0, len(data['densities']) - 1, n_show).astype(int)
    fig, axes = plt.subplots(1, n_show, figsize=(4.2 * n_show, 4.2), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, i in zip(axes, idx):
        n = np.asarray(data['densities'][i])
        dn = np.asarray(data['grads'][i])
        d2n = np.asarray(data['laps'][i])
        ax.plot(x, seed_func(n, dn, d2n) * np.ones_like(n), '--', color=GRAY, lw=1.5,
                label='seed (Thomas-Fermi)')
        ax.plot(x, best_func(n, dn, d2n) * np.ones_like(n), '-', color=RED, lw=3.2,
                alpha=0.85, label='discovered')
        if n_electrons == 1:
            ax.plot(x, _vw(n, dn, d2n), ':', color=BLACK, lw=1.6,
                    label='von Weizsacker 1/8')
        ax.set_xlabel('x')
        ax.set_title(f'potential {i}')
    axes[0].set_ylabel('integrand  t(x)')
    axes[0].legend(loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_run(run_dir, n_show=3):
    rows, settings = _load_run(run_dir)
    scored = [r for r in rows if r.get('score') is not None]
    if not scored:
        raise ValueError('no scored candidates in this run')
    best = max(scored, key=lambda r: r['score'])
    seed = scored[0]

    data = search_lib.precompute_ke_1d_reference(
        n_electrons=settings['n_electrons'],
        n_potentials=settings['n_potentials'],
        n_grid=settings['n_grid'],
        seed=settings['seed'],
        n_test=settings.get('n_test', 0),
    )
    ef = bool(settings.get('enhancement', False))
    seed_func = _make_func(seed['func_str'], seed['params_opt'], ef)
    best_func = _make_func(best['func_str'], best['params_opt'], ef)

    print(f'  seed       iter {seed["iteration"]}  score {seed["score"]:.6g}')
    print(f'  {seed["body"].strip()}')
    print(f'  discovered iter {best["iteration"]}  score {best["score"]:.6g}')
    for line in best['body'].strip().splitlines():
        print(f'  {line}')

    plot_trajectory(rows, os.path.join(run_dir, 'search_trajectory.png'))
    plot_parity(data, seed_func, best_func,
                os.path.join(run_dir, 'parity.png'), settings['n_electrons'])
    plot_integrand(data, seed_func, best_func,
                   os.path.join(run_dir, 'integrand.png'),
                   settings['n_electrons'], n_show)
    plot_sample(data, best_func, os.path.join(run_dir, 'sample.png'),
                0, settings['n_electrons'])
    return [os.path.join(run_dir, name) for name in
            ('search_trajectory.png', 'parity.png', 'integrand.png', 'sample.png')]


def plot_sample(data, best_func, path, index=0, n_electrons=1):
    x = np.asarray(data['x'])
    v = np.asarray(data['potentials'][index])
    n = np.asarray(data['densities'][index])
    dn = np.asarray(data['grads'][index])
    d2n = np.asarray(data['laps'][index])
    fig, (top, mid, bot) = plt.subplots(3, 1, figsize=(7, 8.5), sharex=True)
    top.plot(x, v, '-', color=BLUE, lw=2)
    top.set_ylabel('v(x)  (Ha)')
    top.set_title(f'potential {index},  N = {n_electrons},  '
                  f'exact T = {data["T_ref"][index]:.4f} Ha')
    mid.plot(x, n, '-', color=BLACK, lw=2, label='n(x)')
    mid.plot(x, np.sqrt(np.maximum(n, 0.0)), '--', color=GRAY, lw=1.5,
             label=r'$\psi(x)=\sqrt{n}$')
    mid.set_ylabel('density')
    mid.legend(loc='upper left', frameon=False)
    bot.plot(x, best_func(n, dn, d2n) * np.ones_like(n), '-', color=RED, lw=3.2,
             alpha=0.85, label='discovered')
    if n_electrons == 1:
        bot.plot(x, _vw(n, dn, d2n), ':', color=BLACK, lw=1.6,
                 label=r'von Weizsacker  $\frac{1}{8}n^{\prime 2}/n$')
    bot.set_ylabel('integrand  t(x)')
    bot.set_xlabel('x')
    bot.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--n-show', type=int, default=3)
    args = ap.parse_args()
    for path in plot_run(args.run_dir, args.n_show):
        print(f'  plot: {path}')


if __name__ == '__main__':
    main()
