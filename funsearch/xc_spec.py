"""XC functional discovery via FunSearch + PySCF.

Target: H2 dissociation curve.  Reference: FCI/6-31g.

Each candidate xc_energy(rho, params) provides the functional FORM.
The params are optimised through full SCF cycles against FCI reference
(both energy and density).

Score = -(L_E + L_rho)
  L_E   = RMSE of DFT total energies vs FCI total energies
  L_rho = mean integrated density error  sqrt( int |rho_DFT - rho_FCI|^2 dV )

Every single loss evaluation runs a full SCF at every geometry.
"""
import inspect

import numpy as np
from pyscf import dft, gto
from pyscf.dft import libxc, numint as dft_numint
from scipy.optimize import minimize

MAX_NPARAMS = 10
PARAMS_INIT = [0.1] * MAX_NPARAMS


def _run_scf(xc_func, params, bond_lengths, basis, rho_ref_list, w_ref_list):
    """Run full SCF at each geometry and return (energies, density_errors).

    Both lists may be shorter than bond_lengths if some geometries fail.
    Returns (energies, density_errors, n_ok).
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
            # XC energy density must be negative (physical constraint).
            exc = -np.abs(exc)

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

    energies  = []
    rho_errs  = []
    n_fail    = 0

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

            # SCF density on the quadrature grid
            dm      = mf.make_rdm1()
            ao_vals = dft_numint.eval_ao(mol, mf.grids.coords)
            rho_dft = dft_numint.eval_rho(mol, ao_vals, dm)

            # Integrated L2 density error vs FCI
            rho_fci = rho_ref_list[idx]
            w       = w_ref_list[idx]
            n       = min(len(rho_dft), len(rho_fci), len(w))
            diff    = rho_dft[:n] - rho_fci[:n]
            rho_errs.append(float(np.sqrt(np.dot(diff * diff, w[:n]))))

        except Exception:
            n_fail += 1
            if n_fail >= 3:
                break
            continue

    return energies, rho_errs


def _compute_loss(energies, rho_errs, e_ref):
    """Compute L_E + L_rho from SCF results."""
    if len(energies) == 0:
        return 1e10

    energies = np.asarray(energies, dtype=float)
    e_ref_ok = e_ref[:len(energies)]

    l_energy  = float(np.sqrt(np.mean((energies - e_ref_ok) ** 2)))
    l_density = float(np.mean(rho_errs)) if rho_errs else 0.0

    return l_energy + l_density


@funsearch.run
def evaluate(xc_func, data: dict) -> tuple:
    """Score a candidate XC functional via full SCF param optimisation.

    Args:
        xc_func: Candidate function  xc_energy(rho, params) -> np.ndarray.
        data:    Pre-computed FCI reference dict:
                   bond_lengths, e_ref, rho_ref, w_ref, basis
    """
    bond_lengths = data['bond_lengths']
    e_ref        = np.asarray(data['e_ref'], dtype=float)
    rho_ref_list = data['rho_ref']
    w_ref_list   = data['w_ref']
    basis        = data.get('basis', '6-31g')

    p0 = np.array(PARAMS_INIT, dtype=float)

    # ------------------------------------------------------------------ #
    # Optimise params through full SCF                                     #
    # Each loss evaluation = full SCF at every geometry                    #
    # ------------------------------------------------------------------ #
    def loss(p):
        p = np.clip(p, -50.0, 50.0)
        energies, rho_errs = _run_scf(
            xc_func, p, bond_lengths, basis, rho_ref_list, w_ref_list)
        return _compute_loss(energies, rho_errs, e_ref)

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
    energies, rho_errs = _run_scf(
        xc_func, params_opt, bond_lengths, basis, rho_ref_list, w_ref_list)

    if len(energies) == 0:
        return -float('inf'), {}

    energies_arr = np.asarray(energies, dtype=float)
    e_ref_ok     = e_ref[:len(energies)]
    l_energy  = float(np.sqrt(np.mean((energies_arr - e_ref_ok) ** 2)))
    l_density = float(np.mean(rho_errs)) if rho_errs else 0.0
    
    l_energy_norm = l_energy / np.mean(np.abs(e_ref))
    l_density_norm = l_density / 2
    
    score = -(l_energy_norm + l_density_norm)

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    print(f'  [result] L_E={l_energy:.6f}  L_rho={l_density:.6f}  '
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


