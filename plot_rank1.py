"""Plot H2 dissociation curve: FCI vs FunSearch rank 1 GGA functional."""
import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, vmap
import matplotlib.pyplot as plt
from pyscf import dft, fci, gto, scf
from pyscf.dft import libxc, numint as dft_numint

jax.config.update("jax_enable_x64", True)

params_opt = np.array([-1.162841, 0.58696515, 0.010211609, 0.0016946111, -0.0044931242])
def xc_energy(rho: jnp.ndarray, sigma: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
    sigma_effective = jnp.sqrt(sigma)
    return params[0] * rho ** (1.0 / 3.0) + params[1] * (rho * sigma_effective) / (params[2] + sigma_effective ** (5/3)) + params[3] * rho * jnp.log(1 + params[4] * sigma_effective)

params_jnp = jnp.array(params_opt, dtype=jnp.float64)


# ------------------------------------------------------------------ #
# Build GGA eval_xc with JAX autodiff
# ------------------------------------------------------------------ #
def make_eval_xc(func, params):
    params_j = jnp.array(params, dtype=jnp.float64)

    def f_per_point(r, s, p):
        return func(r, s, p) * r

    df_drho   = grad(f_per_point, argnums=0)
    df_dsigma = grad(f_per_point, argnums=1)

    def _eval_xc(xc_code, rho_in, spin=0, relativity=0, deriv=1,
                 omega=None, verbose=None):
        rho_arr = np.asarray(rho_in, dtype=np.float64)
        if rho_arr.ndim > 1:
            rho0  = rho_arr[0]
            grads = rho_arr[1:4]
            sig   = np.sum(grads ** 2, axis=0)
        else:
            rho0 = rho_arr
            sig  = np.zeros_like(rho0)

        rho_safe   = jnp.array(np.maximum(rho0,  1e-30))
        sigma_safe = jnp.array(np.maximum(sig,   0.0))

        exc = np.array(vmap(func, in_axes=(0, 0, None))(rho_safe, sigma_safe, params_j))
        exc = np.where(np.isfinite(exc), exc, 0.0)

        vxc_tuple = (None, None, None, None)
        if deriv >= 1:
            vrho = np.array(vmap(df_drho, in_axes=(0, 0, None))(rho_safe, sigma_safe, params_j))
            vrho = np.where(np.isfinite(vrho), vrho, 0.0)
            vsigma = np.array(vmap(df_dsigma, in_axes=(0, 0, None))(rho_safe, sigma_safe, params_j))
            vsigma = np.where(np.isfinite(vsigma), vsigma, 0.0)
            vxc_tuple = (vrho, vsigma, None, None)

        return exc, vxc_tuple, None, None
    return _eval_xc


# ------------------------------------------------------------------ #
# Geometry range
# ------------------------------------------------------------------ #
bond_lengths = np.linspace(0.5, 3.0, 50)
basis = '6-31g'

e_fci = []
e_fun = []
e_pbe = []
e_blyp = []

print('Computing PES curves...')
for R in bond_lengths:
    mol = gto.M(atom=f'H 0 0 0; H 0 0 {R}', basis=basis,
                unit='Angstrom', verbose=0)

    # FCI
    mf_hf = scf.RHF(mol)
    mf_hf.verbose = 0
    mf_hf.kernel()
    ci = fci.FCI(mol, mf_hf.mo_coeff)
    ci.verbose = 0
    e, _ = ci.kernel()
    e_fci.append(e)

    # PBE
    mf = dft.RKS(mol); mf.xc = 'pbe'; mf.grids.level = 3; mf.verbose = 0
    mf.kernel()
    e_pbe.append(mf.e_tot if np.isfinite(mf.e_tot) else np.nan)

    # BLYP (best standard GGA on this benchmark)
    mf = dft.RKS(mol); mf.xc = 'blyp'; mf.grids.level = 3; mf.verbose = 0
    mf.kernel()
    e_blyp.append(mf.e_tot if np.isfinite(mf.e_tot) else np.nan)

    # FunSearch GGA
    mf = dft.RKS(mol)
    mf.xc = 'pbe'
    mf.grids.level = 3
    mf.max_cycle = 150
    mf.conv_tol = 1e-6
    mf.verbose = 0
    mf._numint = dft_numint.NumInt()
    libxc.define_xc_(mf._numint, make_eval_xc(xc_energy, params_opt), xctype='GGA')
    mf.kernel()
    e_fun.append(mf.e_tot if np.isfinite(mf.e_tot) else np.nan)

    print(f'  R={R:.3f} Å  FCI={e_fci[-1]:.6f}  PBE={e_pbe[-1]:.6f}  '
          f'BLYP={e_blyp[-1]:.6f}  FunSearch={e_fun[-1]:.6f}')

# ------------------------------------------------------------------ #
# Plot
# ------------------------------------------------------------------ #
e_fci  = np.array(e_fci)
e_fun  = np.array(e_fun)
e_pbe  = np.array(e_pbe)
e_blyp = np.array(e_blyp)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8),
                                height_ratios=[3, 1], sharex=True)

ax1.plot(bond_lengths, e_fci,  'k-',  lw=2.5, label='FCI (exact)')
ax1.plot(bond_lengths, e_pbe,  '-',   lw=1.8, color='tab:green',  label='PBE')
ax1.plot(bond_lengths, e_blyp, '-',   lw=1.8, color='tab:orange', label='BLYP')
ax1.plot(bond_lengths, e_fun,  'r-',  lw=2.0, label='FunSearch GGA')
ax1.set_ylabel('Total Energy (Hartree)', fontsize=13)
ax1.set_title('H$_2$ Dissociation Curve — FunSearch Rank 1 vs FCI', fontsize=14)
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

ax2.axhline(0, color='k', lw=0.8)
ax2.plot(bond_lengths, e_pbe  - e_fci, '-',  lw=1.8, color='tab:green',  label='PBE')
ax2.plot(bond_lengths, e_blyp - e_fci, '-',  lw=1.8, color='tab:orange', label='BLYP')
ax2.plot(bond_lengths, e_fun  - e_fci, 'r-', lw=2.0, label='FunSearch')
ax2.set_xlabel('Bond Length (Å)', fontsize=13)
ax2.set_ylabel('Error vs FCI (Ha)', fontsize=13)
ax2.legend(fontsize=10, loc='upper left')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('rank1_pes.png', dpi=150, bbox_inches='tight')
plt.savefig('rank1_pes.pdf', bbox_inches='tight')
print('\nSaved: rank1_pes.png / .pdf')
plt.show()
