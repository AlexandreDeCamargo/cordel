"""XC functional discovery via FunSearch + PySCF + JAX autodiff.

Target: H2 dissociation curve.  Reference: FCI/6-31g.

Each candidate xc_energy(rho, sigma, params) provides the functional FORM.
  rho   — electron density at a grid point
  sigma — squared density gradient |∇rho|² at that grid point (GGA ingredient)
The params are optimised through full SCF cycles against FCI reference
(both energy and density).

JAX autodiff computes vrho  = d(exc*rho)/d(rho)
                  and vsigma = rho * d(exc)/d(sigma) exactly.

Score = -(L_E + 0.05 * L_rho)
  L_E   = RMSE of DFT total energies vs FCI total energies
  L_rho = mean integrated density error  sqrt( int |rho_DFT - rho_FCI|^2 dV )
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, vmap
from pyscf import dft, gto
from pyscf.dft import libxc, numint as dft_numint
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

MAX_NPARAMS = 10
PARAMS_INIT = [0.738, 0.333, 0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]


def _run_scf(xc_func, params, bond_lengths, basis, rho_ref_list, w_ref_list):
    """Run full SCF at each geometry using JAX autodiff for vrho/vsigma (GGA)."""

    params_jnp = jnp.array(params, dtype=jnp.float64)

    # Energy density per grid point: eps(rho, sigma) * rho
    def f_per_point(r, s, p):
        return xc_func(r, s, p) * r

    df_drho   = grad(f_per_point, argnums=0)   # vrho   = d(eps*rho)/d(rho)
    df_dsigma = grad(f_per_point, argnums=1)   # used to build vsigma

    def eval_xc(xc_code, rho_in, spin=0, relativity=0, deriv=1,
                omega=None, verbose=None):
        try:
            rho_arr = np.asarray(rho_in, dtype=np.float64)

            # GGA: rho_in shape is (4, N) — [0]=rho, [1:4]=grad components
            if rho_arr.ndim > 1:
                rho0  = rho_arr[0]
                grads = rho_arr[1:4]                       # (3, N)
                sig   = np.sum(grads ** 2, axis=0)        # |∇rho|²  shape (N,)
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
            exc = np.where(np.isfinite(exc), exc, 0.0)

            vxc_tuple = (None, None, None, None)
            if deriv >= 1:
                vrho = np.array(
                    vmap(df_drho, in_axes=(0, 0, None))(rho_jnp, sigma_jnp, params_jnp)
                )
                vrho = np.where(np.isfinite(vrho), vrho, 0.0)

                # vsigma = rho * d(exc)/d(sigma)  (PySCF convention)
                vsigma = np.array(
                    vmap(df_dsigma, in_axes=(0, 0, None))(rho_jnp, sigma_jnp, params_jnp)
                )
                vsigma = np.where(np.isfinite(vsigma), vsigma, 0.0)

                vxc_tuple = (vrho, vsigma, None, None)

            return exc, vxc_tuple, None, None

        except Exception:
            n = rho_in.shape[-1] if hasattr(rho_in, 'shape') else 1
            z = np.zeros(n)
            return z, (z, z, None, None), None, None

    energies = []
    rho_errs = []
    n_fail = 0

    for idx, R in enumerate(bond_lengths):
        try:
            mol = gto.M(
                atom=f'H 0 0 0; H 0 0 {R}',
                basis=basis,
                unit='Angstrom',
                verbose=0,
            )
            mf = dft.RKS(mol)
            mf.xc = 'pbe'           # GGA starting guess
            mf.grids.level = 3
            mf.max_cycle = 150
            mf.conv_tol = 1e-6
            mf.verbose = 0

            mf._numint = dft_numint.NumInt()
            libxc.define_xc_(mf._numint, eval_xc, xctype='GGA')

            e_dft = mf.kernel()

            if not np.isfinite(e_dft):
                n_fail += 1
                if n_fail >= 3:
                    break
                continue

            energies.append(float(e_dft))

            dm = mf.make_rdm1()
            ao_vals = dft_numint.eval_ao(mol, mf.grids.coords)
            rho_dft = dft_numint.eval_rho(mol, ao_vals, dm)

            rho_fci = rho_ref_list[idx]
            w = w_ref_list[idx]
            n = min(len(rho_dft), len(rho_fci), len(w))
            diff = rho_dft[:n] - rho_fci[:n]
            rho_errs.append(float(np.sqrt(np.dot(diff * diff, w[:n]))))

        except Exception:
            n_fail += 1
            if n_fail >= 3:
                break
            continue

    return energies, rho_errs


def _compute_loss(energies, rho_errs, e_ref):
    """Compute L_E + alpha * L_rho from SCF results."""
    if len(energies) == 0:
        return 1e10

    energies = np.asarray(energies, dtype=float)
    e_ref_ok = e_ref[:len(energies)]

    l_energy = float(np.sqrt(np.mean((energies - e_ref_ok) ** 2)))
    l_density = float(np.mean(rho_errs)) if rho_errs else 0.0

    return l_energy + 0.05 * l_density


@funsearch.run
def evaluate(xc_func, data: dict) -> tuple:
    """Score a candidate GGA XC functional via full SCF param optimisation.

    Args:
        xc_func: Candidate function  xc_energy(rho, sigma, params) -> jnp scalar.
        data:    Pre-computed FCI reference dict:
                   bond_lengths, e_ref, rho_ref, w_ref, basis
    """
    bond_lengths = data['bond_lengths']
    e_ref = np.asarray(data['e_ref'], dtype=float)
    rho_ref_list = data['rho_ref']
    w_ref_list = data['w_ref']
    basis = data.get('basis', '6-31g')

    p0 = np.array(PARAMS_INIT, dtype=float)

    def loss(p):
        p = np.clip(p, -50.0, 50.0)
        energies, rho_errs = _run_scf(
            xc_func, p, bond_lengths, basis, rho_ref_list, w_ref_list)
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

    if len(energies) == 0:
        return -float('inf'), {}

    energies_arr = np.asarray(energies, dtype=float)
    e_ref_ok = e_ref[:len(energies)]
    l_energy = float(np.sqrt(np.mean((energies_arr - e_ref_ok) ** 2)))
    l_density = float(np.mean(rho_errs)) if rho_errs else 0.0

    score = -(l_energy + 0.05 * l_density)

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    print(f'  [result] L_E={l_energy:.6f}  L_rho={l_density:.6f}  '
          f'score={score:.6f}  p*=[{p_str}]  iters={opt.nit}')
    return score, {'params_opt': params_opt.tolist()}


@funsearch.evolve
def xc_energy(rho: jnp.ndarray, sigma: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
    """Candidate GGA exchange-correlation energy density.

    IMPORTANT: Use jax.numpy (jnp) operations only, not numpy.
    Use params[0], params[1], ... as all numerical coefficients.

    Args:
        rho:    Scalar electron density at a grid point (>= 0).
        sigma:  Scalar squared density gradient |∇rho|² at that point (>= 0).
        params: Free coefficients, optimised automatically each round.

    Returns:
        Scalar exchange-correlation energy density at this grid point.
    """
    # LDA-like seed — GGA correction via sigma will be discovered by FunSearch
    return params[0] * rho ** (1.0 / 3.0) + params[1] * sigma / (rho ** (4.0 / 3.0) + 1e-10)
