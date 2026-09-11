import glob
import os
import re

import numpy as np

from funsearch import nof_scf

DEFAULT_MOLECULE = 'H4_linear'
DEFAULT_BASIS = '6-31g'
DEFAULT_R_RANGE = (0.5, 5.0)
DEFAULT_N_GEOM = 100
DEFAULT_RMAX = None
PATTERNS = ('ppqq', 'pqqp', 'pqpq')
SLOTS = {
    'ppqq': lambda p, q: (p, p, q, q),
    'pqqp': lambda p, q: (p, q, q, p),
    'pqpq': lambda p, q: (p, q, p, q),
}
LS_SIGN_TOL = 1e-13


def _natkey(path):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', path)]


def _r_of_dir(path):
    m = re.search(r'_(\d+)_(\d+)$', os.path.basename(path))
    return float(f'{m.group(1)}.{m.group(2)}') if m else None


def _load_scan(calc_dir):
    occ, rdm, mut = {}, {}, {}
    for root, _, files in os.walk(calc_dir):
        for fn in files:
            if fn.endswith('_occ_spin_summed.npy'):
                occ[root] = os.path.join(root, fn)
            elif fn.endswith('_rdm2_no.npy'):
                rdm[root] = os.path.join(root, fn)
            elif fn.endswith('_mutual_info.npy'):
                mut[root] = os.path.join(root, fn)
    dirs = sorted(set(occ) & set(rdm) & set(mut), key=_natkey)
    if not dirs:
        raise FileNotFoundError(
            f'No complete geometry folders under {calc_dir!r}: need '
            '*_occ_spin_summed.npy, *_rdm2_no.npy and *_mutual_info.npy.')
    n_data = np.clip(np.array([np.load(occ[d]) for d in dirs]), 0.0, 2.0)
    rdm2 = np.array([np.load(rdm[d]) for d in dirs])
    mi = np.array([np.load(mut[d]) for d in dirs])
    r_values = np.array([_r_of_dir(d) for d in dirs], dtype=np.float64)
    return n_data, rdm2, mi, r_values, dirs


def stored_integrals(dirs, basis):
    from pyscf import gto
    ints, e_fci = [], []
    for d in dirs:
        with open(glob.glob(os.path.join(d, '*.py'))[0]) as f:
            atom = re.search(r'atom\s*=\s*"""(.*?)"""', f.read(), re.DOTALL).group(1)
        mol = gto.M(atom=atom, basis=basis, unit='Angstrom', verbose=0)
        c_no = np.load(glob.glob(os.path.join(d, '*_C_no.npy'))[0])
        ints.append(nof_scf.no_integrals(mol, c_no))
        e_fci.append(float(np.load(glob.glob(os.path.join(d, '*_energies.npy'))[0])[1]))
    return ints, np.array(e_fci)


def exchange_matrices(ints):
    return np.array([np.einsum('prrp->pr', m['eri']) for m in ints])


def _hf_rdm2(n_data):
    d = np.eye(n_data.shape[1])
    coul = np.einsum('ap,ar,pq,rs->apqrs', n_data, n_data, d, d)
    exch = np.einsum('ap,ar,ps,qr->apqrs', n_data, n_data, d, d)
    return coul - 0.5 * exch


def _mi_pairing(n_data, mi):
    strength = mi.mean(0)
    norb = n_data.shape[1]
    occ_mean = n_data.mean(0)
    heads = [p for p in range(norb) if occ_mean[p] > 1.0]
    if not heads:
        raise ValueError('no orbital with mean occupation above 1')
    groups = {h: [h] for h in heads}
    for q in range(norb):
        if q in heads:
            continue
        groups[max(heads, key=lambda h: strength[h, q])].append(q)
    pairs = [sorted(g) for g in groups.values() if len(g) > 1]
    if not pairs:
        raise ValueError('mutual-information pairing produced no subspace')
    return pairs


def _same_matrix(norb, pairs):
    same = np.eye(norb)
    for group in pairs:
        for a in group:
            for b in group:
                same[a, b] = 1.0
    return same


def _signs_and_anchors(n_data, rdm2, pairs):
    n_samples, norb = n_data.shape
    signs = np.ones((n_samples, norb))
    anchors = np.zeros((n_samples, norb))
    for group in pairs:
        for s in range(n_samples):
            head = max(group, key=lambda p: n_data[s, p])
            anchors[s, head] = 1.0
            for q in group:
                if q == head:
                    continue
                v = rdm2[s, head, q, head, q]
                if abs(v) > LS_SIGN_TOL:
                    signs[s, q] = 1.0 if v > 0.0 else -1.0
    return signs, anchors


def _coupling(kmat, n, pairs, p, q):
    home = next(i for i, g in enumerate(pairs) if p in g)
    other = [y for i, g in enumerate(pairs) if i != home for y in g]
    if not other:
        return np.zeros(kmat.shape[0])
    wx, wy = n[:, [p, q]], n[:, other]
    k_out = (np.einsum('sx,sxy,sy->s', wx, kmat[:, [p, q]][:, :, other], wy)
             / np.maximum(wx.sum(1) * wy.sum(1), 1e-300))
    total = kmat[:, p, q] + k_out
    return np.where(total > 0.0, k_out / np.where(total > 0.0, total, 1.0), 0.0)


def _build_rows(n_data, rdm2, pairs, kmat):
    n = n_data / 2.0
    delta = 0.5 * rdm2 - 0.5 * _hf_rdm2(n_data)
    norb = n_data.shape[1]
    same = _same_matrix(norb, pairs)
    signs, anchors = _signs_and_anchors(n_data, rdm2, pairs)
    off = ~np.eye(norb, dtype=bool)
    active = [p for p in range(norb) if np.any((same[p] > 0.5) & off[p])]

    feats, anch, cols = [], [], {k: [] for k in PATTERNS}
    pair_ids, ls = [], []
    for p in active:
        for q in active:
            if q <= p or same[p, q] <= 0.5:
                continue
            for k in PATTERNS:
                cols[k].append(delta[(slice(None),) + SLOTS[k](p, q)])
            feats.append(np.column_stack([n[:, p], n[:, q], _coupling(kmat, n, pairs, p, q)]))
            anch.append(np.column_stack([anchors[:, p], anchors[:, q]]))
            pair_ids.append(np.full(n_data.shape[0], p * norb + q))
            ls.append(signs[:, p] * signs[:, q])
    features = np.vstack(feats)
    targets = np.column_stack([np.concatenate(cols[k]) for k in PATTERNS])
    return (features, np.vstack(anch), targets, np.concatenate(pair_ids),
            np.concatenate(ls), active)


def _pnof5(features, anchors):
    a, b = features[:, 0], features[:, 1]
    s = np.where(anchors[:, 0] + anchors[:, 1] > 0.5, -1.0, 1.0)
    return np.column_stack([
        -2.0 * a * b, a * b, s * np.sqrt(np.maximum(a * b, 0.0))])


def precompute_nof_reference(
    molecule: str = DEFAULT_MOLECULE,
    basis: str = DEFAULT_BASIS,
    r_range: tuple[float, float] = DEFAULT_R_RANGE,
    n_geom: int = DEFAULT_N_GEOM,
    rmin: float | None = None,
    rmax: float | None = DEFAULT_RMAX,
    live_tol: float = 1e-3,
    use_mom: bool = True,
    calc_dir: str | None = None,
) -> dict:
    if calc_dir is not None:
        n_data, rdm2, mi, r_values, dirs = _load_scan(calc_dir)
        print(f'Loading 2-RDM scan from {calc_dir}')
        print(f'  {len(r_values)} geometries, {n_data.shape[1]} orbitals, '
              f'R in [{np.nanmin(r_values):.3f}, {np.nanmax(r_values):.3f}]')
        keep = np.ones(len(r_values), dtype=bool)
        if rmin is not None:
            keep &= r_values >= rmin
        if rmax is not None:
            keep &= r_values <= rmax
        if not keep.any():
            raise ValueError(f'R window [{rmin}, {rmax}] kept no geometries')
        n_data, rdm2, mi = n_data[keep], rdm2[keep], mi[keep]
        r_values = r_values[keep]
        print(f'  R window [{rmin}, {rmax}]: kept {int(keep.sum())} geometries')
        try:
            ints, _ = stored_integrals([d for d, k in zip(dirs, keep) if k], basis)
        except (IndexError, AttributeError, OSError) as e:
            raise ValueError(
                f'{calc_dir} lacks the natural orbitals, energies or geometry script of a '
                'geometry, which the third input needs: each folder must hold *_C_no.npy, '
                f'*_energies.npy and its *.py script ({type(e).__name__})') from e
        degeneracy = min(nof_scf._max_degeneracy(o) for o in n_data)
    else:
        grid = np.linspace(r_range[0], r_range[1], n_geom)
        keep = np.ones(len(grid), dtype=bool)
        if rmin is not None:
            keep &= grid >= rmin
        if rmax is not None:
            keep &= grid <= rmax
        if not keep.any():
            raise ValueError(f'R window [{rmin}, {rmax}] kept no geometries')
        print(f'Computing {molecule}/{basis} FCI scan '
              f'({int(keep.sum())} of {n_geom} geometries in '
              f'R = [{r_range[0]}, {r_range[1]}], window [{rmin}, {rmax}], '
              f'MOM {"on" if use_mom else "off"})...')
        n_data, rdm2, mi, r_values, e_fci, degeneracy, ints = nof_scf.compute_scan(
            molecule=molecule, basis=basis, r_values=grid[keep], use_mom=use_mom,
            with_integrals=True, live_tol=live_tol)
        print(f'  E_FCI from {e_fci.min():.8f} to {e_fci.max():.8f} Ha')

    print(f'  smallest relative occupation gap: {degeneracy:.3e}')

    pairs = _mi_pairing(n_data, mi)
    print(f'  subspaces: {pairs}')

    n = n_data / 2.0
    ratio = np.array([rdm2[s, p, p, p, p] / (2.0 * n[s, p])
                      for s in range(len(n_data))
                      for p in range(n_data.shape[1]) if n[s, p] > 1e-6])
    print(f'  Gamma_pppp / 2n_p: mean={ratio.mean():.6f} min={ratio.min():.6f} '
          f'max={ratio.max():.6f}')

    features, anchors, targets, pair_ids, ls_sign, active = _build_rows(
        n_data, rdm2, pairs, exchange_matrices(ints))
    a, b = features[:, 0], features[:, 1]
    live = np.sqrt(np.maximum(a * b, 0.0)) > live_tol
    features, anchors, targets = features[live], anchors[live], targets[live]
    pair_ids, ls_sign = pair_ids[live], ls_sign[live]

    base = _pnof5(features, anchors)
    agree = float(np.mean(np.sign(base[:, 2]) == ls_sign))
    print(f'  active orbitals: {active}')
    print(f'  rows={len(features)} (live, |sqrt(n_p n_q)| > {live_tol:g}), '
          f'pairs={len(np.unique(pair_ids))}')
    print(f'  third input (inter-pair exchange share): min={features[:, 2].min():.4f} '
          f'max={features[:, 2].max():.4f}')
    print(f'  anchor sign law vs data-derived sign: {agree:.6f}')
    if agree < 1.0:
        print('  WARNING: sign law and data disagree on some live rows')

    targets[:, 2] = targets[:, 2] * ls_sign
    base[:, 2] = np.abs(base[:, 2])
    worst_fold = float(targets[:, 2].min())
    print(f'  L target folded by the LS sign; most negative residual sign: '
          f'{worst_fold:.3e}')
    if worst_fold < 0.0:
        print('  WARNING: folded L target is negative on some rows, so the '
              'sign does not factorise and folding is lossy')

    scales = np.mean(np.abs(targets), axis=0)
    print(f'  {"block":>6} {"scale":>11} {"L1 seed":>11} {"L1 rescaled":>12} {"coef":>9}')
    for k in range(3):
        y, bcol = targets[:, k], base[:, k]
        coef = float(bcol @ y / (bcol @ bcol))
        print(f'  {PATTERNS[k]:>6} {scales[k]:>11.4e} '
              f'{np.mean(np.abs(y - bcol)):>11.4e} '
              f'{np.mean(np.abs(y - coef * bcol)):>12.4e} {coef:>9.6f}')

    return {
        'features': features,
        'anchors': anchors,
        'targets': targets,
        'scales': scales,
        'pair_ids': pair_ids,
        'ls_sign': ls_sign,
        'molecule': molecule,
        'basis': basis,
        'calc_dir': calc_dir,
        'r_values': r_values,
        'rmin': rmin,
        'rmax': rmax,
        'live_tol': live_tol,
        'use_mom': use_mom,
        'pairs': pairs,
    }


def stack_systems(systems):
    return {
        'features': np.vstack([s['features'] for s in systems]),
        'targets': np.vstack([s['targets'] for s in systems]),
        'system': np.concatenate([np.full(len(s['features']), i) for i, s in enumerate(systems)]),
        'scales': np.array([s['scales'] for s in systems]),
    }
