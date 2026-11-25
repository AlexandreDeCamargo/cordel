import contextlib
import io
import os
import tempfile

import numpy as np

_BASIS_ALIAS = {
    'sto3g': 'sto-3g', 'sto6g': 'sto-6g',
    '321g': '3-21g', '431g': '4-31g', '631g': '6-31g', '6311g': '6-311g',
    '631gs': '6-31g*', '631gss': '6-31g**',
    'ccpvdz': 'cc-pvdz', 'ccpvtz': 'cc-pvtz', 'ccpvqz': 'cc-pvqz',
    'ccpv5z': 'cc-pv5z',
    'augccpvdz': 'aug-cc-pvdz', 'augccpvtz': 'aug-cc-pvtz',
    'def2svp': 'def2-svp', 'def2tzvp': 'def2-tzvp',
    'pcseg0': 'pcseg-0', 'pcseg1': 'pcseg-1',
}


def psi4_basis(basis):
    key = str(basis).lower().replace('-', '').replace('_', '')
    return _BASIS_ALIAS.get(key, basis)


def molecules():
    from cordel import nof_scf
    return sorted(nof_scf.GEOMETRIES)


def _geometry(molecule, r):
    from cordel import nof_scf
    return '0 1\n' + nof_scf.GEOMETRIES[molecule](float(r)) + '\n'


_QUIET = []


def _quiet_psi4():
    if _QUIET:
        return
    import psi4
    psi4.core.be_quiet()
    _QUIET.append(True)


def _run(mol, basis, ipnof, frozen, start=None):
    import pynof
    _quiet_psi4()
    p = pynof.param(mol, psi4_basis(basis))
    p.ipnof = ipnof
    p.RI = True
    if frozen:
        p.orb_method = 'Frozen'
    p.title = 'validity'
    kw = {} if start is None else dict(C=start[0], n=start[1], fmiug0=start[2])
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        E, C, n, fmiug0 = pynof.compute_energy(mol, p, printmode=False, **kw)
    return float(E), (C, n, fmiug0)


def _install(src, params):
    from pynof import pnof as PP
    PP.CORDEL_SRC = src
    PP.CORDEL_PARAMS = tuple(float(v) for v in params)
    PP._CORDEL_CACHE.clear()


def scan(molecule, basis, r_values, ipnof, frozen=True, src=None, params=None,
         continuation=True):
    import pynof
    if src is not None:
        _install(src, params)
    n_geom = len(r_values)
    best = [None] * n_geom
    orders = [list(range(n_geom))]
    if continuation:
        orders.append(list(range(n_geom))[::-1])
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            for order in orders:
                prev = None
                for k in order:
                    mol = pynof.molecule(_geometry(molecule, r_values[k]))
                    starts = [None] if prev is None else [prev, None]
                    for start in starts:
                        try:
                            e, state = _run(mol, basis, ipnof, frozen, start)
                        except Exception:
                            continue
                        if not np.isfinite(e):
                            continue
                        if best[k] is None or e < best[k][0]:
                            best[k] = (e, state)
                    if continuation and best[k] is not None:
                        prev = best[k][1]
        finally:
            os.chdir(cwd)
    return [b[0] if b is not None else float('nan') for b in best]


def energy(molecule, basis, r, ipnof, frozen=True, src=None, params=None):
    return scan(molecule, basis, [r], ipnof, frozen, src, params,
                continuation=False)[0]


def reference_curve(molecule, basis, r_values, ipnof=5, frozen=True,
                    continuation=True):
    return scan(molecule, basis, r_values, ipnof, frozen,
                continuation=continuation)


def _ref_worker(q, args):
    q.put(reference_curve(*args))


def reference_curve_isolated(molecule, basis, r_values, ipnof=5, frozen=True,
                             continuation=True):
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    p = ctx.Process(target=_ref_worker,
                    args=(q, (molecule, basis, list(r_values), ipnof, frozen,
                              continuation)))
    p.start()
    out = q.get()
    p.join()
    return out


def curve_error(e_nof, e_ref):
    a = np.asarray(e_nof, dtype=np.float64)
    b = np.asarray(e_ref, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return float('nan')
    return float(np.mean(np.abs(a[ok] - b[ok])))


def check_curve(src, params, molecule, basis, r_values, e_ref,
                no_pairing=False, frozen=True, margin=0.1, continuation=True):
    ipnof = 10 if no_pairing else 9
    try:
        e_nof = scan(molecule, basis, r_values, ipnof, frozen, src, params,
                     continuation=continuation)
    except Exception as exc:
        return None, None, 'pynof failed: %s' % type(exc).__name__
    eo = np.asarray(e_nof, dtype=np.float64)
    er = np.asarray(e_ref, dtype=np.float64)
    ok = np.isfinite(eo) & (np.abs(eo) < 1e4)
    if not ok.all():
        bad = [r for r, k in zip(r_values, ok) if not k]
        return None, e_nof, 'non-finite energy at %d of %d geometries (R = %s)' % (
            len(bad), len(r_values),
            ', '.join('%.3f' % r for r in bad[:5]) + (' ...' if len(bad) > 5 else ''))
    v_err = curve_error(eo, er)
    below = er - eo
    if margin >= 0.0 and np.any(below > margin):
        i = int(np.argmax(below))
        return v_err, e_nof, (
            'below the exact energy by %.3f Ha at R = %.3f' % (below[i], r_values[i]))
    return v_err, e_nof, ''
