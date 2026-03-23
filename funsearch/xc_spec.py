"""Discover an LDA XC functional for H2 via FunSearch + PySCF."""
import numpy as np
from pyscf import dft, gto
from pyscf.dft import libxc, numint as dft_numint
from scipy.optimize import minimize
import inspect

MAX_NPARAMS = 4


@funsearch.run
def evaluate(xc_func, data: dict) -> tuple:
    bond_lengths = data['bond_lengths']
    e_ref = np.asarray(data['e_ref'])
    rho_ref = data['rho_ref']
    w_ref = data['w_ref']
    exc_ref = data['exc_ref']

    # Read params from the function's current defaults (warm-started from previous round)
    sig = inspect.signature(xc_func)
    pdef = sig.parameters.get('params')
    p0 = np.array([-0.738, 0.333, 0.0, 0.0])
    if pdef is not None and pdef.default is not inspect.Parameter.empty:
        p0 = np.asarray(pdef.default, dtype=float).ravel()[:MAX_NPARAMS].copy()

    # Grid fitting (cheap, no SCF) — optimise params against LDA reference
    def grid_loss(p):
        total = 0.0
        for rho, w, exc_r in zip(rho_ref, w_ref, exc_ref):
            exc_p = np.asarray(xc_func(rho, p), dtype=float)
            dE = float(np.dot((exc_p - exc_r) * rho, w))
            total += dE * dE
        return total / len(rho_ref)
    res = minimize(grid_loss, p0, method='Nelder-Mead',
                   options={'maxiter': 400, 'xatol': 1e-7, 'fatol': 1e-9})
    params_opt = res.x

    # Build eval_xc wrapper
    def _eval_xc(xc_code, rho_in, spin=0, relativity=0, deriv=1,
                 omega=None, verbose=None):
        rho_arr = np.asarray(rho_in, dtype=float)
        if rho_arr.ndim > 1:
            rho_arr = rho_arr[0]
        rho_safe = np.maximum(rho_arr, 0.0)
        exc = np.asarray(xc_func(rho_safe, params_opt), dtype=float)
        vrho = None
        if deriv >= 1:
            dr = 1e-5 * np.maximum(rho_safe, 1e-10)
            dexc = (xc_func(rho_safe + dr, params_opt) -
                    xc_func(rho_safe - dr, params_opt)) / (2.0 * dr)
            vrho = exc + rho_safe * dexc
        return exc, (vrho, None, None, None), None, None

    # SCF at each geometry
    energies = []
    for R in bond_lengths:
        mol = gto.M(atom=f'H 0 0 0; H 0 0 {R}', basis='6-31g',
                     unit='Angstrom', verbose=0)
        mf = dft.RKS(mol)
        mf.xc = 'lda,vwn'
        mf.grids.level = 3
        mf.max_cycle = 150
        mf.conv_tol = 1e-6
        mf.verbose = 0
        mf._numint = dft_numint.NumInt()
        libxc.define_xc_(mf._numint, _eval_xc, xctype='LDA')
        energies.append(mf.kernel())

    # Score
    energies = np.array(energies)
    rmse = float(np.sqrt(np.mean((energies - e_ref) ** 2)))
    scale = float(np.max(np.abs(e_ref))) + 1e-10
    score = -rmse / scale

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    return score, {'default_args': f'rho: np.ndarray, params: np.ndarray = np.array([{p_str}])'}


@funsearch.evolve
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([1.0,0.0, 0.0, 0.0])) -> np.ndarray:
    """XC energy density per electron as a function of electron density.

    Args:
        rho:    1-D array of electron density values at grid points (>= 0).
        params: Free coefficients (max 4), optimised automatically each round.

    Returns:
        1-D array, same shape as rho.
    """
    return params[0] * rho + params[1]

