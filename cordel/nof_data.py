import glob
import json
import os
import re

import numpy as np

from cordel import nof_scf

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


SCAN_CACHE_DIR = os.environ.get(
    'CORDEL_SCAN_CACHE',
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scan_cache'))


def _scan_cache_path(molecule, basis, r_range, n_geom, rmin, rmax, live_tol,
                     use_mom, method, doci_orbitals):
    import hashlib
    key = json.dumps([molecule, basis, list(r_range), n_geom, rmin, rmax, live_tol,
                      bool(use_mom), method, doci_orbitals], sort_keys=True)
    tag = hashlib.sha1(key.encode()).hexdigest()[:12]
    return os.path.join(SCAN_CACHE_DIR, f'{molecule}_{basis}_{method}_{tag}.npz')


def _scan_cache_load(*args):
    path = _scan_cache_path(*args)
    if not os.path.exists(path):
        return None
    try:
        z = np.load(path, allow_pickle=False)
        ints = [{'e_nuc': float(a), 'h1': b, 'eri': c}
                for a, b, c in zip(z['e_nuc'], z['h1'], z['eri'])]
        return (z['n_data'], z['rdm2'], z['mi'], z['r_values'], z['e_fci'],
                float(z['degeneracy']), ints)
    except Exception:
        return None


def _scan_cache_save(*args):
    meta, payload = args[:10], args[10:]
    n_data, rdm2, mi, r_values, e_fci, degeneracy, ints = payload
    path = _scan_cache_path(*meta)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, n_data=n_data, rdm2=rdm2, mi=mi, r_values=r_values,
                 e_fci=e_fci, degeneracy=degeneracy,
                 e_nuc=np.array([m['e_nuc'] for m in ints]),
                 h1=np.array([m['h1'] for m in ints]),
                 eri=np.array([m['eri'] for m in ints]))
        print(f'  scan cached to {path}')
    except Exception as exc:
        print(f'  WARNING: could not cache scan ({exc})')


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


def _sdp_floor(rdm2):
    norb = rdm2.shape[1]
    out = []
    for g in rdm2:
        m = g.transpose(0, 2, 1, 3).reshape(norb * norb, norb * norb)
        out.append(float(np.linalg.eigvalsh(0.5 * (m + m.T)).min()))
    return float(np.min(out))


def functional_rdm2(n_data, pred, pair_ids, ls):
    ngeo, norb = n_data.shape
    n = n_data / 2.0
    out = _hf_rdm2(n_data)
    diag = np.arange(norb)
    out[:, diag, diag, diag, diag] += 2.0 * n * (1.0 - n)
    for k in range(len(pair_ids) // ngeo):
        p, q = divmod(int(pair_ids[k * ngeo]), norb)
        sl = slice(k * ngeo, (k + 1) * ngeo)
        ok = np.all(np.isfinite(pred[sl]), axis=1)
        dj, dk, dl = pred[sl, 0], pred[sl, 1], pred[sl, 2] * ls[sl]
        for x, y in ((p, q), (q, p)):
            out[ok, x, x, y, y] += 2.0 * dj[ok]
            out[ok, x, y, y, x] += 2.0 * dk[ok]
            out[ok, x, y, x, y] += 2.0 * dl[ok]
    return out


def energies(ints, n_data, rdm2):
    return np.array([
        m['e_nuc'] + float(np.diag(m['h1']) @ n) + 0.5 * float(np.einsum('pqrs,pqrs', m['eri'], g))
        for m, n, g in zip(ints, n_data, rdm2)])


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
    pairs = [sorted(g) for g in groups.values()]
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


def _inter_coupling(kmat, n, pairs, p, q):
    def own(x):
        mates = [y for y in next(g for g in pairs if x in g) if y != x]
        w = n[:, mates]
        return np.einsum('sy,sy->s', w, kmat[:, x, mates]) / np.maximum(w.sum(1), 1e-300)
    k_pq = kmat[:, p, q]
    total = k_pq + 0.5 * (own(p) + own(q))
    return np.where(total > 0.0, k_pq / np.where(total > 0.0, total, 1.0), 0.0)


def _inter_rows(n_data, rdm2, pairs, kmat):
    n = n_data / 2.0
    delta = 0.5 * rdm2 - 0.5 * _hf_rdm2(n_data)
    norb = n_data.shape[1]
    home = {p: i for i, g in enumerate(pairs) for p in g}
    feats, cols, pair_ids = [], {k: [] for k in PATTERNS}, []
    for p in sorted(home):
        for q in sorted(home):
            if q <= p or home[p] == home[q]:
                continue
            for k in PATTERNS:
                cols[k].append(delta[(slice(None),) + SLOTS[k](p, q)])
            first = n[:, p] >= n[:, q]
            feats.append(np.column_stack([
                np.where(first, n[:, p], n[:, q]),
                np.where(first, n[:, q], n[:, p]),
                _inter_coupling(kmat, n, pairs, p, q)]))
            pair_ids.append(np.full(n_data.shape[0], p * norb + q))
    if not feats:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=int)
    return (np.vstack(feats), np.column_stack([np.concatenate(cols[k]) for k in PATTERNS]),
            np.concatenate(pair_ids))


def _row_integrals(ints, pair_ids, geo, norb):
    eri = np.array([m['eri'] for m in ints])
    p, q = np.divmod(pair_ids.astype(int), norb)
    return np.column_stack([eri[geo, p, p, q, q], eri[geo, p, q, q, p], eri[geo, p, q, p, q]])


def _quad_keys(norb, pairs):
    import itertools
    home = {p: i for i, g in enumerate(pairs) for p in g}
    canon = lambda i: min([i, (i[1], i[0], i[3], i[2]), (i[2], i[3], i[0], i[1]),
                           (i[3], i[2], i[1], i[0])])
    keys, seen = [], set()
    for idx in itertools.permutations(sorted(home), 4):
        if len({home[x] for x in idx}) != 2:
            continue
        if sum(home[x] == home[idx[0]] for x in idx) != 2:
            continue
        key = canon(idx)
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
    return keys


def _quad_rows(n_data, rdm2, pairs, ints):
    n = n_data / 2.0
    ngeo, norb = n_data.shape
    eri = np.array([m['eri'] for m in ints])
    hdiag = np.array([np.diag(m['h1']) for m in ints])
    feats, targets, row_ids, integral = [], [], [], []
    for p, q, s, t in _quad_keys(norb, pairs):
        feats.append(np.column_stack([
            n[:, p], n[:, q], n[:, s], n[:, t],
            eri[:, p, q, s, t], eri[:, p, t, s, q],
            hdiag[:, p] + hdiag[:, s] - hdiag[:, q] - hdiag[:, t]]))
        targets.append(0.5 * rdm2[:, p, q, s, t])
        integral.append(eri[:, p, q, s, t])
        row_ids.append(np.full(ngeo, ((p * norb + q) * norb + s) * norb + t))
    if not feats:
        raise ValueError('no four-index rows: the pairing found fewer than two subspaces')
    return (np.vstack(feats), np.concatenate(targets), np.concatenate(integral),
            np.concatenate(row_ids))


def jkl_law_from_run(run_dir, features):
    import glob as _glob
    with open(_glob.glob(os.path.join(run_dir, 'evaluations_*.jsonl'))[0]) as f:
        rows = [json.loads(line) for line in f]
    best = max(rows, key=lambda r: r['score'])
    ns = {'np': np}
    exec(best['func_str'], ns)
    law = ns[best['func_str'].split('def ', 1)[1].split('(', 1)[0].strip()]
    nargs = law.__code__.co_argcount - 1
    with np.errstate(all='ignore'):
        out = law(*[features[:, k] for k in range(nargs)],
                  np.asarray(best['params_opt'], dtype=np.float64))
    pred = np.column_stack([np.asarray(v, dtype=np.float64) * np.ones(len(features))
                            for v in out])
    return np.where(np.isfinite(pred), pred, 0.0), best


def _canon_orbit(t):
    p, q, r, s = t
    return min((p, q, r, s), (q, p, s, r), (r, s, p, q), (s, r, q, p))


def _class_rows(n_data, rdm2, ints):
    import itertools
    ngeo, norb = n_data.shape
    n = n_data / 2.0
    eri = np.array([m['eri'] for m in ints])
    orbits = {}
    for t in itertools.product(range(norb), repeat=4):
        orbits.setdefault(_canon_orbit(t), []).append(t)
    feats, targ, wts, fam, geo, keys = [], [], [], [], [], []
    for k in sorted(orbits):
        p, q, r, s = k
        distinct = len({p, q, r, s})
        counts = sorted([[p, q, r, s].count(y) for y in {p, q, r, s}])
        if distinct == 1 or (distinct == 2 and counts == [2, 2]):
            continue
        cl = 0 if distinct == 3 else 1 if distinct == 4 else 2
        ind = np.zeros((ngeo, 3))
        ind[:, cl] = 1.0
        feats.append(np.column_stack([n[:, p], n[:, q], n[:, r], n[:, s], ind]))
        targ.append(0.5 * rdm2[:, p, q, r, s])
        wts.append(len(orbits[k]) * eri[:, p, q, r, s])
        fam.append(np.full(ngeo, cl))
        geo.append(np.arange(ngeo))
        keys.append(k)
    return (np.vstack(feats), np.concatenate(targ), np.concatenate(wts),
            np.concatenate(fam).astype(int), np.concatenate(geo), keys)


def _beyond_rows(n_data, rdm2, pairs, ints):
    n = n_data / 2.0
    ngeo, norb = n_data.shape
    eri = np.array([m['eri'] for m in ints])
    hdiag = np.array([np.diag(m['h1']) for m in ints])
    kmat = exchange_matrices(ints)
    delta = 0.5 * rdm2 - 0.5 * _hf_rdm2(n_data)
    same = _same_matrix(norb, pairs)
    signs, _ = _signs_and_anchors(n_data, rdm2, pairs)
    z = np.zeros(ngeo)
    feats, targ, wts, fam, geo = [], [], [], [], []

    def push(f, t, w, k, s_flag):
        ind = np.zeros((ngeo, 4))
        ind[:, k if k < 4 else k - 4] = 1.0
        feats.append(np.column_stack(f + [np.full(ngeo, s_flag), ind]))
        targ.append(t)
        wts.append(w)
        fam.append(np.full(ngeo, k))
        geo.append(np.arange(ngeo))

    for p in range(norb):
        for q in range(p + 1, norb):
            intra = same[p, q] > 0.5
            off = 0 if intra else 4
            s_flag = 1.0 if intra else 0.0
            cpl = z if intra else _inter_coupling(kmat, n, pairs, p, q)
            first = n[:, p] >= n[:, q]
            a = np.where(first, n[:, p], n[:, q])
            b = np.where(first, n[:, q], n[:, p])
            ls = signs[:, p] * signs[:, q]
            push([a, b, cpl, z, z, z, z], delta[:, p, p, q, q],
                 2.0 * eri[:, p, p, q, q], 0 + off, s_flag)
            push([a, b, cpl, z, z, z, z], delta[:, p, q, q, p],
                 2.0 * eri[:, p, q, q, p], 1 + off, s_flag)
            push([a, b, cpl, z, z, z, z], delta[:, p, q, p, q] * ls,
                 2.0 * eri[:, p, q, p, q] * ls, 2 + off, s_flag)

    for p, q, s, t in _quad_keys(norb, pairs):
        push([n[:, p], n[:, q], n[:, s], n[:, t],
              eri[:, p, q, s, t], eri[:, p, t, s, q],
              hdiag[:, p] + hdiag[:, s] - hdiag[:, q] - hdiag[:, t]],
             0.5 * rdm2[:, p, q, s, t], 4.0 * eri[:, p, q, s, t], 3, 0.0)

    return (np.vstack(feats), np.concatenate(targ), np.concatenate(wts),
            np.concatenate(fam).astype(int), np.concatenate(geo))


def _beyond_rows_marker():
    return None


def quad_base_rdm2(rdm2):
    import itertools
    out = rdm2.copy()
    norb = rdm2.shape[1]
    for idx in itertools.permutations(range(norb), 4):
        out[(slice(None),) + idx] = 0.0
    return out


def _build_rows(n_data, rdm2, pairs, kmat, sign_pairs=None):
    n = n_data / 2.0
    delta = 0.5 * rdm2 - 0.5 * _hf_rdm2(n_data)
    norb = n_data.shape[1]
    same = _same_matrix(norb, pairs)
    signs, anchors = _signs_and_anchors(n_data, rdm2, sign_pairs or pairs)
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
            first = n[:, p] >= n[:, q]
            feats.append(np.column_stack([
                np.where(first, n[:, p], n[:, q]),
                np.where(first, n[:, q], n[:, p]),
                _coupling(kmat, n, pairs, p, q)]))
            anch.append(np.column_stack([
                np.where(first, anchors[:, p], anchors[:, q]),
                np.where(first, anchors[:, q], anchors[:, p])]))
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
    method: str = 'fci',
    doci_orbitals: str = 'oo',
    use_mom: bool = True,
    calc_dir: str | None = None,
    inter: bool = False,
    quad: bool = False,
    quad_base: str = 'fci',
    beyond: bool = False,
    no_pairing: bool = False,
    target_floor: float | None = None,
    classes: bool = False,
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
            ints, e_fci = stored_integrals([d for d, k in zip(dirs, keep) if k], basis)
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
        print(f'Computing {molecule}/{basis} {method.upper()} scan '
              f'({int(keep.sum())} of {n_geom} geometries in '
              f'R = [{r_range[0]}, {r_range[1]}], window [{rmin}, {rmax}], '
              f'MOM {"on" if use_mom else "off"})...')
        cached = _scan_cache_load(molecule, basis, r_range, n_geom, rmin, rmax,
                                  live_tol, use_mom, method, doci_orbitals)
        if cached is not None:
            n_data, rdm2, mi, r_values, e_fci, degeneracy, ints = cached
            print(f'  loaded from {_scan_cache_path(molecule, basis, r_range, n_geom, rmin, rmax, live_tol, use_mom, method, doci_orbitals)}')
        else:
            n_data, rdm2, mi, r_values, e_fci, degeneracy, ints = nof_scf.compute_scan(
                molecule=molecule, basis=basis, r_values=grid[keep], use_mom=use_mom,
                with_integrals=True, live_tol=live_tol, method=method,
                doci_orbitals=doci_orbitals)
            _scan_cache_save(molecule, basis, r_range, n_geom, rmin, rmax, live_tol,
                             use_mom, method, doci_orbitals,
                             n_data, rdm2, mi, r_values, e_fci, degeneracy, ints)
        print(f'  E_FCI from {e_fci.min():.8f} to {e_fci.max():.8f} Ha')

    print(f'  smallest relative occupation gap: {degeneracy:.3e}')

    mi_pairs = _mi_pairing(n_data, mi)
    pairs = [list(range(n_data.shape[1]))] if no_pairing else mi_pairs
    print(f'  subspaces: {pairs}')

    n = n_data / 2.0
    ratio = np.array([rdm2[s, p, p, p, p] / (2.0 * n[s, p])
                      for s in range(len(n_data))
                      for p in range(n_data.shape[1]) if n[s, p] > 1e-6])
    print(f'  Gamma_pppp / 2n_p: mean={ratio.mean():.6f} min={ratio.min():.6f} '
          f'max={ratio.max():.6f}')

    kmat = exchange_matrices(ints)
    features, anchors, targets, pair_ids, ls_sign, active = _build_rows(
        n_data, rdm2, pairs, kmat, sign_pairs=mi_pairs)
    ngeo, norb = n_data.shape
    geo = np.tile(np.arange(ngeo), len(pair_ids) // ngeo)
    a, b = features[:, 0], features[:, 1]
    same_rows = (features, targets, pair_ids, ls_sign, geo)
    if target_floor is not None:
        npair = len(pair_ids) // ngeo
        mag = np.abs(targets).max(axis=1)
        keep = np.concatenate([
            np.full(ngeo, mag[k * ngeo:(k + 1) * ngeo].max() > target_floor)
            for k in range(npair)])
        features, anchors, targets = features[keep], anchors[keep], targets[keep]
        pair_ids, ls_sign, geo = pair_ids[keep], ls_sign[keep], geo[keep]
        a, b = features[:, 0], features[:, 1]
    live = np.sqrt(np.maximum(a * b, 0.0)) > live_tol
    features, anchors, targets = features[live], anchors[live], targets[live]
    pair_ids, ls_sign, geo = pair_ids[live], ls_sign[live], geo[live]

    base = _pnof5(features, anchors)
    agree = float(np.mean(np.sign(base[:, 2]) == ls_sign))
    print(f'  active orbitals: {active}')
    print(f'  rows={len(features)} (live, |sqrt(n_p n_q)| > {live_tol:g}'
          + (f', |target| > {target_floor:g}' if target_floor is not None else '')
          + f'), pairs={len(np.unique(pair_ids))}')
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
    scales = np.maximum(scales, 1e-2 * scales.max())
    print(f'  {"block":>6} {"scale":>11} {"L1 seed":>11} {"L1 rescaled":>12} {"coef":>9}')
    for k in range(3):
        y, bcol = targets[:, k], base[:, k]
        coef = float(bcol @ y / (bcol @ bcol))
        print(f'  {PATTERNS[k]:>6} {scales[k]:>11.4e} '
              f'{np.mean(np.abs(y - bcol)):>11.4e} '
              f'{np.mean(np.abs(y - coef * bcol)):>12.4e} {coef:>9.6f}')

    extra = {}
    if classes:
        c_feats, c_targets, c_weight, c_fam, c_geo, c_keys = _class_rows(
            n_data, rdm2, ints)
        base_pred = np.column_stack([
            -2.0 * np.maximum(same_rows[0][:, 0] * same_rows[0][:, 1], 0.0),
            np.maximum(same_rows[0][:, 0] * same_rows[0][:, 1], 0.0),
            np.sqrt(np.maximum(same_rows[0][:, 0] * same_rows[0][:, 1], 0.0))])
        e_base = energies(ints, n_data, functional_rdm2(
            n_data, base_pred, same_rows[2], same_rows[3]))
        c_scales = np.array([float(np.mean(np.abs(c_targets[c_fam == k])))
                             if (c_fam == k).any() else 0.0 for k in range(3)])
        c_scales = np.maximum(c_scales, 1e-2 * c_scales.max())
        e_scale = float(np.mean(np.abs(e_base - e_fci)))
        exact = e_base + np.bincount(c_geo, weights=c_targets * c_weight,
                                     minlength=len(e_base))
        print(f'  residual-class rows={len(c_targets)} '
              f'(three-index/four-index/pppq '
              f'{[int((c_fam == k).sum()) for k in range(3)]}); '
              f'PNOF5 baseline misses {e_scale * 1e3:.2f} mHa, all classes exact '
              f'leaves {np.abs(exact - e_fci).max() * 1e3:.2e} mHa at worst')
        return {
            'features': c_feats, 'targets': c_targets, 'weight': c_weight,
            'family': c_fam, 'geo': c_geo,
            'live': np.ones(len(c_targets), dtype=bool), 'scales': c_scales,
            'e_base': e_base, 'e_fci': np.asarray(e_fci, dtype=np.float64),
            'e_scale': e_scale, 'molecule': molecule, 'basis': basis,
            'r_values': r_values, 'rmin': rmin, 'rmax': rmax,
            'live_tol': live_tol, 'method': method, 'use_mom': use_mom,
            'calc_dir': calc_dir, 'pairs': pairs, 'classes': True,
        }
    if beyond:
        b_feats, b_targets, b_weight, b_fam, b_geo = _beyond_rows(n_data, rdm2, pairs, ints)
        b_live = np.prod(np.maximum(b_feats[:, :2], 0.0), axis=1) ** 0.5 > live_tol
        b_live |= b_feats[:, 11] > 0.5
        e_base = energies(ints, n_data, functional_rdm2(
            n_data, np.zeros((0, 3)), np.zeros(0, dtype=int), np.zeros(0)))
        b_scales = np.array([float(np.mean(np.abs(b_targets[(b_fam == k) & b_live])))
                             if ((b_fam == k) & b_live).any() else 0.0
                             for k in range(7)])
        b_scales = np.maximum(b_scales, 1e-2 * b_scales.max())
        e_scale = float(np.mean(np.abs(e_base - e_fci)))
        exact = e_base + np.bincount(b_geo, weights=b_targets * b_weight,
                                     minlength=len(e_base))
        print(f'  beyond-JKL rows={len(b_targets)} '
              f'(intra J/K/L, 4-index, inter J/K/L '
              f'{[int((b_fam == k).sum()) for k in range(7)]}); '
              f'mean field misses {e_scale * 1e3:.1f} mHa, all four channels exact '
              f'leaves {np.abs(exact - e_fci).max() * 1e3:.1f} mHa at worst')
        return {
            'features': b_feats, 'targets': b_targets, 'weight': b_weight,
            'family': b_fam, 'geo': b_geo, 'live': b_live, 'scales': b_scales,
            'e_base': e_base, 'e_fci': np.asarray(e_fci, dtype=np.float64),
            'e_scale': e_scale, 'molecule': molecule, 'basis': basis,
            'r_values': r_values, 'rmin': rmin, 'rmax': rmax, 'live_tol': live_tol,
            'method': method, 'use_mom': use_mom, 'calc_dir': calc_dir,
            'pairs': pairs, 'beyond': True,
        }
    if quad:
        q_feats, q_targets, q_integral, q_ids = _quad_rows(n_data, rdm2, pairs, ints)
        q_geo = np.tile(np.arange(ngeo), len(q_ids) // ngeo)
        q_live = np.prod(np.maximum(q_feats[:, :4], 0.0), axis=1) ** 0.25 > live_tol
        if quad_base == 'pnof5':
            _ab = np.maximum(features[:, 0] * features[:, 1], 0.0)
            _jkl = np.column_stack([-2.0 * _ab, _ab, np.sqrt(_ab)])
        elif quad_base != 'fci':
            _jkl, _best = jkl_law_from_run(quad_base, features)
            print(f'  J/K/L baseline from {quad_base} '
                  f'(score {_best["score"]:.4g}, iteration {_best["iteration"]})')
        else:
            _jkl = None
        if _jkl is None:
            e_base = energies(ints, n_data, quad_base_rdm2(rdm2))
        else:
            e_base = energies(ints, n_data,
                              functional_rdm2(n_data, _jkl, pair_ids, ls_sign))
        weight = float(np.mean(np.abs(e_base - e_fci)))
        if float(np.mean(np.abs(q_targets[q_live]))) < 1e-6 or weight < 1e-6:
            raise ValueError(
                f'the four-index elements of {molecule}/{basis} vanish (mean |element| '
                f'{float(np.mean(np.abs(q_targets[q_live]))):.1e}, energy {weight * 1e3:.1e} mHa), '
                'so there is nothing for this mode to fit: the pairs of this system do not '
                'correlate with each other')
        print(f'  four-index rows={len(q_feats)} ({int(q_live.sum())} live), '
              f'{len(q_ids) // ngeo} symmetry-unique elements; they carry '
              f'{np.mean(np.abs(e_base - e_fci)) * 1e3:.1f} mHa on average, '
              f'{np.abs(e_base - e_fci).max() * 1e3:.1f} mHa at worst')
        return {
            'quad': True,
            'features': q_feats,
            'targets': q_targets,
            'integral': q_integral,
            'live': q_live,
            'geo': q_geo,
            'pair_ids': q_ids,
            'e_base': e_base,
            'e_fci': np.asarray(e_fci, dtype=np.float64),
            'scales': float(np.mean(np.abs(q_targets[q_live]))),
            'molecule': molecule,
            'basis': basis,
            'r_values': r_values,
            'rmin': rmin,
            'rmax': rmax,
            'live_tol': live_tol,
            'use_mom': use_mom,
            'calc_dir': calc_dir,
            'pairs': pairs,
        }
    if inter:
        s_feats, s_targets, s_ids, s_ls, s_geo = same_rows
        s_targets = s_targets.copy()
        s_targets[:, 2] *= s_ls
        x_feats, x_targets, x_ids = _inter_rows(n_data, rdm2, pairs, kmat)
        x_geo = np.tile(np.arange(ngeo), len(x_ids) // ngeo)
        all_ids = np.concatenate([s_ids, x_ids])
        all_geo = np.concatenate([s_geo, x_geo])
        features = np.vstack([np.column_stack([s_feats, np.ones(len(s_feats))]),
                              np.column_stack([x_feats, np.zeros(len(x_feats))])])
        all_live = np.sqrt(np.maximum(features[:, 0] * features[:, 1], 0.0)) > live_tol
        e_base = energies(ints, n_data, functional_rdm2(
            n_data, np.zeros((0, 3)), np.zeros(0, dtype=int), np.zeros(0)))
        print(f'  inter-pair rows={len(x_feats)} ({int(all_live[len(s_feats):].sum())} live), '
              f'fitted through the energy; mean-field energy misses '
              f'{np.mean(np.abs(e_base - e_fci)) * 1e3:.1f} mHa on average')
        all_sign = np.concatenate([s_ls, np.ones(len(x_ids))])
        extra = {
            'inter': True,
            'live': all_live,
            'geo': all_geo,
            'jkl_int': _row_integrals(ints, all_ids, all_geo, norb),
            'sign': all_sign,
            'e_base': e_base,
            'e_fci': np.asarray(e_fci, dtype=np.float64),
            'full_features': features,
            'full_pair_ids': all_ids,
            'full_ls_sign': all_sign,
            'full_geo': all_geo,
        }
        targets = np.vstack([s_targets, x_targets])
        pair_ids = all_ids

    out = {
        'features': features,
        'anchors': anchors,
        'n_data': n_data,
        'targets': targets,
        'scales': scales,
        'pair_ids': pair_ids,
        'ls_sign': ls_sign,
        'geo': geo,
        'full_features': same_rows[0],
        'full_pair_ids': same_rows[2],
        'full_ls_sign': same_rows[3],
        'full_geo': same_rows[4],
        'sdp_floor': _sdp_floor(rdm2),
        'molecule': molecule,
        'basis': basis,
        'calc_dir': calc_dir,
        'r_values': r_values,
        'rmin': rmin,
        'rmax': rmax,
        'live_tol': live_tol,
        'use_mom': use_mom,
        'pairs': pairs,
        **extra,
    }
    if 'jkl_int' not in out:
        out['jkl_int'] = _row_integrals(ints, pair_ids, geo, norb)
        out['sign'] = ls_sign
        out['e_base'] = energies(ints, n_data, functional_rdm2(
            n_data, np.zeros((0, 3)), np.zeros(0, dtype=int), np.zeros(0)))
        out['e_fci'] = np.asarray(e_fci, dtype=np.float64)
    return out


def stack_systems(systems):
    if systems[0].get('classes'):
        if len(systems) > 1:
            raise ValueError('--nof-classes fits one molecule at a time')
        return systems[0]
    if systems[0].get('beyond'):
        if len(systems) > 1:
            raise ValueError('--nof-beyond fits one molecule at a time')
        return systems[0]
    stacked = {
        'features': np.vstack([s['features'] for s in systems]),
        'targets': np.vstack([s['targets'] for s in systems]),
        'system': np.concatenate([np.full(len(s['features']), i) for i, s in enumerate(systems)]),
        'scales': np.array([s['scales'] for s in systems]),
        'nrep': [{'n_data': s['n_data'], 'features': s['full_features'],
                  'pair_ids': s['full_pair_ids'], 'ls_sign': s['full_ls_sign'],
                  'geo': s['full_geo'], 'sdp_floor': s['sdp_floor']}
                 for s in systems],
    }
    offsets = np.cumsum([0] + [len(s['e_fci']) for s in systems[:-1]])
    stacked.update({
        'geo': np.concatenate([s['geo'] + o for s, o in zip(systems, offsets)]),
        'jkl_int': np.vstack([s['jkl_int'] for s in systems]),
        'sign': np.concatenate([s['sign'] for s in systems]),
        'e_base': np.concatenate([s['e_base'] for s in systems]),
        'e_fci': np.concatenate([s['e_fci'] for s in systems]),
        'geo_system': np.concatenate([np.full(len(s['e_fci']), i)
                                      for i, s in enumerate(systems)]),
    })
    if systems[0].get('quad'):
        offsets = np.cumsum([0] + [len(s['e_fci']) for s in systems[:-1]])
        return {
            'features': np.vstack([s['features'] for s in systems]),
            'targets': np.concatenate([s['targets'] for s in systems]),
            'integral': np.concatenate([s['integral'] for s in systems]),
            'live': np.concatenate([s['live'] for s in systems]),
            'system': np.concatenate([np.full(len(s['features']), i)
                                      for i, s in enumerate(systems)]),
            'scales': np.array([s['scales'] for s in systems]),
            'geo': np.concatenate([s['geo'] + o for s, o in zip(systems, offsets)]),
            'e_base': np.concatenate([s['e_base'] for s in systems]),
            'e_fci': np.concatenate([s['e_fci'] for s in systems]),
            'geo_system': np.concatenate([np.full(len(s['e_fci']), i)
                                          for i, s in enumerate(systems)]),
        }
    if systems[0].get('inter'):
        offsets = np.cumsum([0] + [len(s['e_fci']) for s in systems[:-1]])
        stacked.update({
            'geo': np.concatenate([s['geo'] + o for s, o in zip(systems, offsets)]),
            'jkl_int': np.vstack([s['jkl_int'] for s in systems]),
            'sign': np.concatenate([s['sign'] for s in systems]),
            'live': np.concatenate([s['live'] for s in systems]),
            'e_base': np.concatenate([s['e_base'] for s in systems]),
            'e_fci': np.concatenate([s['e_fci'] for s in systems]),
            'geo_system': np.concatenate([np.full(len(s['e_fci']), i)
                                          for i, s in enumerate(systems)]),
        })
    return stacked
