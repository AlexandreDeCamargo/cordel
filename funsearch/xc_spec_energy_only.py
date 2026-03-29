"""XC functional discovery via FunSearch + PySCF.

Target: H2 dissociation curve.  Reference: FCI/6-31g.

Each candidate xc_energy(rho, params) provides the functional FORM.
The params are optimised through full SCF cycles against FCI reference
(energy only — no density comparison).

Score = -L_E
  L_E   = RMSE of DFT total energies vs FCI total energies

Every single loss evaluation runs a full SCF at every geometry.
"""
import inspect

import numpy as np
from pyscf import dft, gto
from pyscf.dft import libxc, numint as dft_numint
from scipy.optimize import minimize

MAX_NPARAMS = 10
PARAMS_INIT = [0.1] * MAX_NPARAMS


def _run_scf(xc_func, params, bond_lengths, basis):
    """Run full SCF at each geometry and return (energies, indices).

    Returns only energies — no density computation.
    indices tracks which bond_lengths succeeded (for matching with e_ref).
    """
    def eval_xc(xc_code, rho_in, spin=0, relativity=0, deriv=1,
                omega=None, verbose=None):
        try:
            rho_arr = np.asarray(rho_in, dtype=float)
            if rho_arr.ndim > 1:
                rho_arr = rho_arr[0]
            rho_safe = np.maximum(rho_arr, 0.0)

            exc = np.asarray(xc_func(rho_safe, params), dtype=float)
            exc = np.where(np.isfinite(exc), exc, 0.0)
            exc = np.abs(exc)

            vxc_tuple = (None, None, None, None)
            if deriv >= 1:
                dr   = 1e-5 * np.maximum(rho_safe, 1e-10)
                ep   = xc_func(rho_safe + dr, params)
                em   = xc_func(rho_safe - dr, params)
                dexc = np.where(np.isfinite(ep) & np.isfinite(em),
                                (ep - em) / (2.0 * dr), 0.0)
                vrho = exc + rho_safe * dexc
                vrho = np.where(np.isfinite(vrho), vrho, 0.0)
                vxc_tuple = (vrho, None, None, None)

            return exc, vxc_tuple, None, None

        except Exception as e:
            n = rho_in.shape[-1] if hasattr(rho_in, 'shape') else 1
            z = np.zeros(n)
            return z, (z, None, None, None), None, None

    energies = []
    indices  = []
    n_fail   = 0

    for idx, R in enumerate(bond_lengths):
        try:
            mol = gto.M(
                atom=f'H 0 0 0; H 0 0 {R}',
                basis=basis,
                unit='Angstrom',
                verbose=0,
            )
            mf             = dft.RKS(mol)
            mf.xc          = 'lda,vwn'
            mf.grids.level = 3
            mf.max_cycle   = 150
            mf.conv_tol    = 1e-6
            mf.verbose     = 0

            mf._numint = dft_numint.NumInt()
            libxc.define_xc_(mf._numint, eval_xc, xctype='LDA')

            e_dft = mf.kernel()

            if not np.isfinite(e_dft):
                n_fail += 1
                if n_fail >= 3:
                    break
                continue

            energies.append(float(e_dft))
            indices.append(idx)

        except Exception:
            n_fail += 1
            if n_fail >= 3:
                break
            continue

    return energies, indices


def _compute_loss(energies, indices, e_ref):
    """Compute L_E from SCF results (energy only)."""
    if len(energies) == 0:
        return 1e10

    energies = np.asarray(energies, dtype=float)
    e_ref_ok = e_ref[indices]

    l_energy = float(np.sqrt(np.mean((energies - e_ref_ok) ** 2)))
    return l_energy


@funsearch.run
def evaluate(xc_func, data: dict) -> tuple:
    """Score a candidate XC functional via full SCF param optimisation.

    Energy-only loss — no density comparison.

    Args:
        xc_func: Candidate function  xc_energy(rho, params) -> np.ndarray.
        data:    Pre-computed FCI reference dict:
                   bond_lengths, e_ref, basis
    """
    bond_lengths = data['bond_lengths']
    e_ref        = np.asarray(data['e_ref'], dtype=float)
    basis        = data.get('basis', '6-31g')

    p0 = np.array(PARAMS_INIT, dtype=float)

    # ------------------------------------------------------------------ #
    # Optimise params through full SCF                                     #
    # Each loss evaluation = full SCF at every geometry                    #
    # ------------------------------------------------------------------ #
    def loss(p):
        p = np.clip(p, -50.0, 50.0)
        energies, indices = _run_scf(xc_func, p, bond_lengths, basis)
        return _compute_loss(energies, indices, e_ref)

    opt = minimize(
        loss, p0, method='Nelder-Mead',
        options={
            'maxiter': 100,
            'xatol': 1e-2,
            'fatol': 1e-2,
        },
    )
    params_opt = np.clip(opt.x, -50.0, 50.0)

    # ------------------------------------------------------------------ #
    # Final score with optimised params                                    #
    # ------------------------------------------------------------------ #
    energies, indices = _run_scf(xc_func, params_opt, bond_lengths, basis)

    if len(energies) == 0:
        return -float('inf'), {}

    energies_arr = np.asarray(energies, dtype=float)
    e_ref_ok     = e_ref[indices]
    l_energy  = float(np.sqrt(np.mean((energies_arr - e_ref_ok) ** 2)))

    l_energy_norm = l_energy / np.mean(np.abs(e_ref))

    score = -l_energy_norm

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    print(f'  [result] L_E={l_energy:.6f}  '
          f'score={score:.6f}  p*=[{p_str}]  iters={opt.nit}')
    return score, {'params_opt': params_opt.tolist()}


@funsearch.evolve
def xc_energy(rho: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Candidate exchange-correlation energy density as a function of density.

    Args:
        rho:    1-D array of non-negative electron density values at grid points.
        params: Free coefficients, optimised automatically each round.

    Returns:
        1-D array that represents the exchange correlation energy for H2.
    """
    rho_safe = np.maximum(rho, 1e-30)
    exchange = params[0] * rho_safe ** params[1]
    rs = (params[2] / (params[3] * rho_safe)) ** params[4]
    correlation = params[5] * np.log(rs + params[6]) + params[7] * rs
    A = params[8] * rho_safe ** params[9]
    return exchange + correlation + A
