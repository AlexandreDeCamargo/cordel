"""XC functional discovery via FunSearch + PySCF.

Target: H2 dissociation curve.  Reference: FCI/6-31g.

Each candidate xc_energy(rho, params) is:
  1. Cheaply fitted (params optimised against precomputed LDA grid data — no SCF).
  2. Plugged into PySCF as a custom LDA-type XC and run through a full SCF at
     every geometry.  Score = -(0.7 * RMSE_energy + 0.3 * mean_density_error).

Variable names are intentionally generic so the LLM cannot recognise the
target from physics prior alone.

MAX_NPARAMS = 4:  params[0..3] give one coefficient + one exponent per pair,
enough to represent any two-term power-law combination of the density.
"""
import inspect
import sys

import numpy as np
from pyscf import dft, gto
from pyscf.dft import numint as dft_numint
from scipy.optimize import minimize

MAX_NPARAMS = 4


@funsearch.run
def evaluate(xc_func, data: dict) -> tuple:
    """Score a candidate XC functional via PySCF DFT.

    Args:
        xc_func: Candidate function  xc_energy(rho, params) -> np.ndarray.
                 rho:    1-D array of non-negative electron density values.
                 params: 1-D array of MAX_NPARAMS free coefficients.
        data:    Pre-computed reference dict (built once by run_xc()):
                   bond_lengths  – list of H-H distances (Å)
                   e_ref         – FCI total energies (Ha)
                   rho_ref       – list of reference density arrays (LDA grid)
                   w_ref         – list of quadrature weight arrays
                   exc_ref       – list of reference XC energy-density arrays
    """
    bond_lengths = data['bond_lengths']
    e_ref        = np.asarray(data['e_ref'], dtype=float)
    rho_ref_list = data['rho_ref']
    w_ref_list   = data['w_ref']
    exc_ref_list = data['exc_ref']

    # ------------------------------------------------------------------ #
    # 1.  Cheap param fit on precomputed density grids  (no SCF per step) #
    # ------------------------------------------------------------------ #
    sig  = inspect.signature(xc_func)
    pdef = sig.parameters.get('params')
    if pdef is not None and pdef.default is not inspect.Parameter.empty:
        try:
            p0 = np.asarray(pdef.default, dtype=float).ravel()[:MAX_NPARAMS].copy()
            if len(p0) < MAX_NPARAMS:
                p0 = np.pad(p0, (0, MAX_NPARAMS - len(p0)))
        except Exception:
            p0 = np.array([-0.738, 0.333, 0.0, 0.0])
    else:
        p0 = np.array([-0.738, 0.333, 0.0, 0.0])

    p0 = np.clip(p0, -50.0, 50.0)

    def grid_loss(p: np.ndarray) -> float:
        total = 0.0
        for rho, w, exc_r in zip(rho_ref_list, w_ref_list, exc_ref_list):
            try:
                exc_p = np.asarray(xc_func(rho, p), dtype=float)
                if not np.all(np.isfinite(exc_p)):
                    return 1e10
                dE = float(np.dot((exc_p - exc_r) * rho, w))
                total += dE * dE
            except Exception:
                return 1e10
        return total / max(len(rho_ref_list), 1)

    opt = minimize(
        grid_loss, p0, method='Nelder-Mead',
        options={'maxiter': 400, 'xatol': 1e-7, 'fatol': 1e-9},
    )
    params_opt = np.clip(opt.x, -50.0, 50.0)

    # ------------------------------------------------------------------ #
    # 2.  Build PySCF eval_xc wrapper                                     #
    # ------------------------------------------------------------------ #
    def make_eval_xc(func, p):
        def _eval_xc(xc_code, rho_in, spin=0, relativity=0, deriv=1,
                     omega=None, verbose=None):
            try:
                rho_arr = np.asarray(rho_in, dtype=float)
                # Handle both (N,) LDA and (4,N) GGA formats
                if rho_arr.ndim > 1:
                    rho_arr = rho_arr[0]
                rho_safe = np.maximum(rho_arr, 0.0)

                exc = np.asarray(func(rho_safe, p), dtype=float)
                exc = np.where(np.isfinite(exc), exc, 0.0)

                vxc_tuple = (None, None, None, None)
                if deriv >= 1:
                    dr   = 1e-5 * np.maximum(rho_safe, 1e-10)
                    ep   = func(rho_safe + dr, p)
                    em   = func(rho_safe - dr, p)
                    dexc = np.where(np.isfinite(ep) & np.isfinite(em),
                                    (ep - em) / (2.0 * dr), 0.0)
                    vrho = exc + rho_safe * dexc
                    vrho = np.where(np.isfinite(vrho), vrho, 0.0)
                    vxc_tuple = (vrho, None, None, None)

                return exc, vxc_tuple, None, None

            except Exception as e:
                print(f'eval_xc error: {e}', file=sys.stderr)
                n = rho_in.shape[-1] if hasattr(rho_in, 'shape') else 1
                exc_z = np.zeros(n)
                return exc_z, (exc_z, None, None, None), None, None

        return _eval_xc

    eval_xc_fn = make_eval_xc(xc_func, params_opt)

    # ------------------------------------------------------------------ #
    # 3.  Full SCF at each geometry                                        #
    #     Key: set mf.xc = 'lda' so PySCF knows this is an LDA xctype,   #
    #     then patch _numint.eval_xc so our function is used instead.     #
    # ------------------------------------------------------------------ #
    energies_dft  = []
    densities_dft = []

    for R in bond_lengths:
        try:
            mol = gto.M(
                atom=f'H 0 0 0; H 0 0 {R}',
                basis='6-31g',
                unit='Angstrom',
                verbose=0,
            )
            mf             = dft.RKS(mol)
            mf.xc          = 'lda,vwn'     # sets xctype=LDA; overridden below
            mf.grids.level = 3
            mf.max_cycle   = 150
            mf.conv_tol    = 1e-6
            mf.verbose     = 0

            # Directly patch eval_xc on a fresh NumInt instance so we don't
            # mutate the class-level default.
            mf._numint          = dft_numint.NumInt()
            mf._numint.eval_xc  = eval_xc_fn

            e_dft = mf.kernel()

            if not np.isfinite(e_dft):
                print(f'R={R:.2f}: non-finite energy {e_dft}', file=sys.stderr)
                continue   # skip bad geometry, do NOT abort

            energies_dft.append(float(e_dft))

            # Collect SCF density on the quadrature grid
            dm      = mf.make_rdm1()
            ao_vals = dft_numint.eval_ao(mol, mf.grids.coords)
            rho_dft = dft_numint.eval_rho(mol, ao_vals, dm)
            densities_dft.append(rho_dft)

            if not mf.converged:
                print(f'R={R:.2f}: SCF not converged (E={e_dft:.6f})',
                      file=sys.stderr)

        except Exception as e:
            print(f'R={R:.2f}: exception: {e}', file=sys.stderr)
            continue   # skip, do NOT abort

    if len(energies_dft) == 0:
        return -float('inf'), {}

    energies_dft = np.asarray(energies_dft, dtype=float)
    n_ok = len(energies_dft)

    # ------------------------------------------------------------------ #
    # 4.  Energy score  (vs FCI reference)                                #
    # ------------------------------------------------------------------ #
    # Align to the geometries that actually succeeded
    e_ref_ok = e_ref[:n_ok]
    rmse_E   = float(np.sqrt(np.mean((energies_dft - e_ref_ok) ** 2)))
    scale_E  = float(np.max(np.abs(e_ref_ok))) + 1e-10
    score_E  = -rmse_E / scale_E

    # ------------------------------------------------------------------ #
    # 5.  Density score  (integrated L2 vs. reference LDA density)        #
    # ------------------------------------------------------------------ #
    density_errors = []
    for rho_d, rho_r, w in zip(densities_dft, rho_ref_list[:n_ok],
                                w_ref_list[:n_ok]):
        n    = min(len(rho_d), len(rho_r), len(w))
        diff = rho_d[:n] - rho_r[:n]
        density_errors.append(float(np.sqrt(np.dot(diff * diff, w[:n]))))
    score_D = -float(np.mean(density_errors)) if density_errors else 0.0

    score = 0.7 * score_E + 0.3 * score_D

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    return score, {
        'default_args': (
            f'rho: np.ndarray, '
            f'params: np.ndarray = np.array([{p_str}])'
        ),
    }


@funsearch.evolve
def xc_energy(
    rho: np.ndarray,
    params: np.ndarray = np.array([-0.738, 0.333, 0.0, 0.0]),
) -> np.ndarray:
    """Candidate XC energy density per electron as a function of local density.

    Args:
        rho:    1-D array of non-negative scalar values at DFT grid points.
        params: Free coefficients, automatically optimised each round (max 4).
                  params[0], params[1] — first term:  scale * rho^exponent
                  params[2], params[3] — second term: scale * rho^exponent

    Returns:
        1-D array of the same shape as rho (typically negative values).

    The default values shown here are the best found so far — build on them.
    """
    return params[0] * rho ** params[1]
