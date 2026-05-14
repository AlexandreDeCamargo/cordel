import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, vmap
from pyscf import dft, gto
from pyscf.dft import libxc, numint as dft_numint
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

MAX_NPARAMS = 5
PARAMS_INIT = [0.738, 0.333, 0.0, 0.0, 0.0]


class CandidateFailed(Exception):
    pass


def _run_scf(xc_func, params, bond_lengths, basis, rho_ref_list, w_ref_list):

    params_jnp = jnp.array(params, dtype=jnp.float64)

    def f_per_point(r, s, p):
        return xc_func(r, s, p) * r

    df_drho   = grad(f_per_point, argnums=0)
    df_dsigma = grad(f_per_point, argnums=1)

    def eval_xc(xc_code, rho_in, spin=0, relativity=0, deriv=1,
                omega=None, verbose=None):
        rho_arr = np.asarray(rho_in, dtype=np.float64)

        if rho_arr.ndim > 1:
            rho0  = rho_arr[0]
            grads = rho_arr[1:4]
            sig   = np.sum(grads ** 2, axis=0)
        else:
            rho0 = rho_arr
            sig  = np.zeros_like(rho0)

        rho_safe   = np.maximum(rho0,  1e-30)
        sigma_safe = np.maximum(sig,   0.0)

        rho_jnp   = jnp.array(rho_safe)
        sigma_jnp = jnp.array(sigma_safe)

        exc = np.array(
            vmap(xc_func, in_axes=(0, 0, None))(rho_jnp, sigma_jnp, params_jnp)
        )
        if not np.all(np.isfinite(exc)):
            raise CandidateFailed('non-finite exc')

        vxc_tuple = (None, None, None, None)
        if deriv >= 1:
            vrho = np.array(
                vmap(df_drho, in_axes=(0, 0, None))(rho_jnp, sigma_jnp, params_jnp)
            )
            if not np.all(np.isfinite(vrho)):
                raise CandidateFailed('non-finite vrho')

            vsigma = np.array(
                vmap(df_dsigma, in_axes=(0, 0, None))(rho_jnp, sigma_jnp, params_jnp)
            )
            if not np.all(np.isfinite(vsigma)):
                raise CandidateFailed('non-finite vsigma')

            vxc_tuple = (vrho, vsigma, None, None)

        return exc, vxc_tuple, None, None

    energies = []
    rho_errs = []

    for idx, R in enumerate(bond_lengths):
        mol = gto.M(
            atom=f'H 0 0 0; H 0 0 {R}',
            basis=basis,
            unit='Angstrom',
            verbose=0,
        )
        mf = dft.RKS(mol)
        mf.xc = 'pbe'
        mf.grids.level = 3
        mf.max_cycle = 150
        mf.conv_tol = 1e-6
        mf.verbose = 0

        mf._numint = dft_numint.NumInt()
        libxc.define_xc_(mf._numint, eval_xc, xctype='GGA')

        e_dft = mf.kernel()

        if not np.isfinite(e_dft) or not mf.converged:
            raise CandidateFailed(f'SCF did not converge at R={R}')

        energies.append(float(e_dft))

        dm = mf.make_rdm1()
        ao_vals = dft_numint.eval_ao(mol, mf.grids.coords)
        rho_dft = dft_numint.eval_rho(mol, ao_vals, dm)

        if not np.all(np.isfinite(rho_dft)):
            raise CandidateFailed(f'non-finite rho_dft at R={R}')

        rho_fci = rho_ref_list[idx]
        w = w_ref_list[idx]
        n = min(len(rho_dft), len(rho_fci), len(w))
        diff = rho_dft[:n] - rho_fci[:n]
        rho_errs.append(float(np.sqrt(np.dot(diff * diff, w[:n]))))

    return energies, rho_errs


def _compute_loss(energies, rho_errs, e_ref):
    energies = np.asarray(energies, dtype=float)
    l_energy = float(np.sqrt(np.mean((energies - e_ref) ** 2)))
    l_density = float(np.mean(rho_errs)) if rho_errs else 0.0
    return l_energy + 0.05 * l_density


@funsearch.run
def evaluate(xc_func, data: dict) -> tuple:
    """Score a candidate GGA XC functional via full SCF param optimisation."""
    bond_lengths = data['bond_lengths']
    e_ref = np.asarray(data['e_ref'], dtype=float)
    rho_ref_list = data['rho_ref']
    w_ref_list = data['w_ref']
    basis = data.get('basis', '6-31g')

    p0 = np.array(PARAMS_INIT, dtype=float)

    def loss(p):
        p = np.clip(p, -50.0, 50.0)
        try:
            energies, rho_errs = _run_scf(
                xc_func, p, bond_lengths, basis, rho_ref_list, w_ref_list)
        except CandidateFailed:
            return 1e10
        return _compute_loss(energies, rho_errs, e_ref)

    opt = minimize(
        loss, p0, method='Nelder-Mead',
        options={
            'maxiter': 300,
            'xatol': 1e-2,
            'fatol': 1e-2,
        },
    )
    params_opt = np.clip(opt.x, -50.0, 50.0)

    energies, rho_errs = _run_scf(
        xc_func, params_opt, bond_lengths, basis, rho_ref_list, w_ref_list)

    energies_arr = np.asarray(energies, dtype=float)
    l_energy = float(np.sqrt(np.mean((energies_arr - e_ref) ** 2)))
    l_density = float(np.mean(rho_errs)) if rho_errs else 0.0

    score = -(l_energy + 0.05 * l_density)

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    print(f'  [result] L_E={l_energy:.6f}  L_rho={l_density:.6f}  '
          f'score={score:.6f}  p*=[{p_str}]  iters={opt.nit}')
    return score, {'params_opt': params_opt.tolist()}


@funsearch.evolve
def xc_energy(rho: jnp.ndarray, sigma: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
    return params[0] * rho ** (1.0 / 3.0) + params[1] * sigma / (rho ** (4.0 / 3.0) + 1e-10)
