import argparse
import glob
import json
import os

import numpy as np

from funsearch import nof_data
from funsearch import nof_plots

import plot_energy_pair as pep

TOL = 1e-6


def analyse(run_dir):
    st = json.load(open(os.path.join(run_dir, 'nof_settings.json')))['systems'][0]
    raw = [json.loads(l) for l in
           open(sorted(glob.glob(os.path.join(run_dir, 'evaluations_*.jsonl')))[-1])]
    rows = {r['iteration']: r for r in raw if r.get('score') is not None}
    hof, best = [], float('inf')
    for r in raw:
        if r.get('score') is None:
            continue
        if -float(r['score']) < best:
            best = -float(r['score'])
            hof.append(r['iteration'])

    scan = nof_plots._stored_scan(st) if st.get('calc_dir') else nof_plots._runtime_scan(st)
    n_data, rdm2, r_values, e_fci, ints = scan
    kmat = nof_data.exchange_matrices(ints)
    features, _, _, pair_ids, ls, _ = nof_data._build_rows(n_data, rdm2, st['pairs'], kmat)
    everywhere = np.ones(len(features), dtype=bool)
    live = np.sqrt(np.maximum(features[:, 0] * features[:, 1], 0.0)) > st['live_tol']
    control = float(np.abs(nof_data.energies(ints, n_data, rdm2) - e_fci).max())

    ref = nof_plots._predict(rows[hof[-1]]['func_str'], rows[hof[-1]]['params_opt'],
                             features, everywhere)
    scale = [float(np.mean(np.abs(ref[live, k]))) for k in range(3)]
    out = []
    for it in hof:
        r = rows[it]
        full = nof_plots._predict(r['func_str'], r['params_opt'], features, everywhere)
        e = nof_data.energies(ints, n_data, nof_data.functional_rdm2(n_data, full, pair_ids, ls))
        d = (e - e_fci) * 1e3
        rel = [float(np.nanmax(np.abs(full[live, k] - ref[live, k])) / s) if s else 0.0
               for k, s in enumerate(scale)]
        out.append(dict(it=it, loss=-float(r['score']),
                        mx=float(np.abs(d).max()), npe=float(d.max() - d.min()),
                        diff=''.join('D' if v > TOL else '=' for v in rel),
                        bad=int(np.sum(~np.all(np.isfinite(full), axis=1)))))
    return st, control, float(np.max(e_fci) - np.min(e_fci)) * 1e3, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    a = ap.parse_args()
    st, control, well, rows = analyse(a.run_dir)
    print(f'{pep._title(st)}   FCI 2-RDM rebuilds E_FCI to {control:.1e} Ha   '
          f'well depth {well:.1f} mHa')
    print(f"{'iter':>6} {'loss':>11} {'max|dE| mHa':>13} {'NPE mHa':>11} {'JKL':>5} {'bad':>5}")
    for r in rows:
        print(f"{r['it']:6d} {r['loss']:11.3e} {r['mx']:13.4g} {r['npe']:11.4g} "
              f"{r['diff']:>5} {r['bad']:5d}")
    json.dump(rows, open(os.path.join(a.run_dir, 'hof_energies.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
