"""XC functional discovery via FunSearch + PySCF + JAX autodiff.

Target: H2 dissociation curve.  Reference: FCI/6-31g.

Each candidate xc_energy(rho, params) provides the functional FORM.
The params are optimised through full SCF cycles against FCI reference
(both energy and density).

JAX autodiff computes vrho = d(exc*rho)/d(rho) exactly — no finite differences.

Score = -(L_E + 0.05 * L_rho)
  L_E   = RMSE of DFT total energies vs FCI total energies
  L_rho = mean integrated density error  sqrt( int |rho_DFT - rho_FCI|^2 dV )
"""
import time as _time
import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, vmap
from pyscf import dft, gto
from pyscf.dft import libxc, numint as dft_numint
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

MAX_NPARAMS = 3
PARAMS_INIT = [0.738, 0.333, 0.0]


def _t(msg: str, _t0: list = [_time.time()]) -> None:  # noqa: B006
    elapsed = _time.time() - _t0[0]
    print(f'  [xc_debug] {elapsed:7.1f}s  {msg}', flush=True)


def _run_scf(xc_func, params, bond_lengths, basis, rho_ref_list, w_ref_list):
    """Run full SCF at each geometry using JAX autodiff for vrho."""

    params_jnp = jnp.array(params, dtype=jnp.float64)

    # vrho = d(exc * rho)/d(rho) per grid point, computed via JAX
    def f_per_point(r, p):
        return xc_func(r, p) * r

    df_drho = grad(f_per_point, argnums=0)

    def eval_xc(xc_code, rho_in, spin=0, relativity=0, deriv=1,
                omega=None, verbose=None):
        try:
            rho_arr = np.asarray(rho_in, dtype=np.float64)
            if rho_arr.ndim > 1:
                rho_arr = rho_arr[0]
            rho_safe = np.maximum(rho_arr, 1e-30)

            rho_jnp = jnp.array(rho_safe)
            exc = np.array(vmap(xc_func, in_axes=(0, None))(rho_jnp, params_jnp))
            exc = np.where(np.isfinite(exc), exc, 0.0)

            vxc_tuple = (None, None, None, None)
            if deriv >= 1:
                vrho = np.array(vmap(df_drho, in_axes=(0, None))(rho_jnp, params_jnp))
                vrho = np.where(np.isfinite(vrho), vrho, 0.0)
                vxc_tuple = (vrho, None, None, None)

            return exc, vxc_tuple, None, None

        except Exception:
            n = rho_in.shape[-1] if hasattr(rho_in, 'shape') else 1
            z = np.zeros(n)
            return z, (z, None, None, None), None, None

    energies = []
    rho_errs = []
    n_fail = 0
    _scf_t0 = _time.time()

    for idx, R in enumerate(bond_lengths):
        _geom_t0 = _time.time()
        try:
            mol = gto.M(
                atom=f'H 0 0 0; H 0 0 {R}',
                basis=basis,
                unit='Angstrom',
                verbose=0,
            )
            mf = dft.RKS(mol)
            mf.xc = 'lda,vwn'
            mf.grids.level = 3
            mf.max_cycle = 150
            mf.conv_tol = 1e-6
            mf.verbose = 0

            mf._numint = dft_numint.NumInt()
            libxc.define_xc_(mf._numint, eval_xc, xctype='LDA')

            e_dft = mf.kernel()

            if not np.isfinite(e_dft):
                n_fail += 1
                if n_fail >= 3:
                    break
                continue

            energies.append(float(e_dft))
            _t(f'  geom {idx:3d} R={R:.3f}Å SCF done  ({_time.time()-_geom_t0:.1f}s)')

            dm = mf.make_rdm1()
            ao_vals = dft_numint.eval_ao(mol, mf.grids.coords)
            rho_dft = dft_numint.eval_rho(mol, ao_vals, dm)

            rho_fci = rho_ref_list[idx]
            w = w_ref_list[idx]
            n = min(len(rho_dft), len(rho_fci), len(w))
            diff = rho_dft[:n] - rho_fci[:n]
            rho_errs.append(float(np.sqrt(np.dot(diff * diff, w[:n]))))

        except Exception as e:
            _t(f'  geom {idx:3d} R={R:.3f}Å FAILED: {e}  ({_time.time()-_geom_t0:.1f}s)')
            n_fail += 1
            if n_fail >= 3:
                break
            continue

    _t(f'_run_scf complete: {len(energies)}/{len(bond_lengths)} geoms  '
       f'total={_time.time()-_scf_t0:.1f}s')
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
    """Score a candidate XC functional via full SCF param optimisation.

    Args:
        xc_func: Candidate function  xc_energy(rho, params) -> jnp scalar.
        data:    Pre-computed FCI reference dict:
                   bond_lengths, e_ref, rho_ref, w_ref, basis
    """
    _t('evaluate() START')
    bond_lengths = data['bond_lengths']
    e_ref = np.asarray(data['e_ref'], dtype=float)
    rho_ref_list = data['rho_ref']
    w_ref_list = data['w_ref']
    basis = data.get('basis', '6-31g')

    p0 = np.array(PARAMS_INIT, dtype=float)

    # Warm up JAX JIT on a dummy call so compilation cost shows up here, not
    # inside the optimizer loop.
    _t('JAX warm-up (first jit/vmap trace) START')
    try:
        _dummy = jnp.array([1e-3], dtype=jnp.float64)
        _ = vmap(xc_func, in_axes=(0, None))(_dummy, jnp.array(p0))
    except Exception as e:
        _t(f'JAX warm-up FAILED: {e}')
    _t('JAX warm-up DONE')

    _loss_calls = [0]

    def loss(p):
        _loss_calls[0] += 1
        if _loss_calls[0] == 1:
            _t('optimizer: first loss() call (first SCF batch)')
        p = np.clip(p, -50.0, 50.0)
        energies, rho_errs = _run_scf(
            xc_func, p, bond_lengths, basis, rho_ref_list, w_ref_list)
        return _compute_loss(energies, rho_errs, e_ref)

    _t('Nelder-Mead optimization START')
    opt = minimize(
        loss, p0, method='Nelder-Mead',
        options={
            'maxiter': 300,
            'xatol': 1e-2,
            'fatol': 1e-2,
        },
    )
    _t(f'Nelder-Mead DONE  iters={opt.nit}  loss_calls={_loss_calls[0]}')
    params_opt = np.clip(opt.x, -50.0, 50.0)

    _t('final SCF evaluation START')
    energies, rho_errs = _run_scf(
        xc_func, params_opt, bond_lengths, basis, rho_ref_list, w_ref_list)
    _t('final SCF evaluation DONE')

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
def xc_energy(rho: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
    """Candidate exchange-correlation energy density as a function of density.

    IMPORTANT: Use jax.numpy (jnp) operations only, not numpy.
    Use params[0], params[1], ... as all numerical coefficients.

    Args:
        rho:    Scalar electron density value at a grid point (>= 0).
        params: Free coefficients, optimised automatically each round.

    Returns:
        Scalar exchange-correlation energy density at this grid point.
    """
    return params[0] * rho ** (1.0 / 3.0)
