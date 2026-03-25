"""Sanity check: verify that a custom XC functional plugged into PySCF
produces physically consistent results across the H2 dissociation curve.

Tests per geometry:
  1. Electron count conserved (integral of rho = 2)
  2. Energy decomposition: T_s + V_ne + E_J + E_xc + V_nn = E_tot
  3. Custom vs LDA vs FCI comparison
"""
import numpy as np
from pyscf import dft, fci, gto, scf
from pyscf.dft import libxc, numint as dft_numint


# -- A FunSearch-generated functional to test --
def xc_energy(rho, params=np.array([-0.738, 0.333, -0.01, 0.005])):
    exchange = params[0] * rho ** params[1]
    correlation = (params[2] + params[3]) * np.log(np.maximum(rho, 1e-30))
    return exchange + correlation


def build_eval_xc(xc_func, params):
    """Wrap xc_func into PySCF's eval_xc interface (LDA)."""
    def eval_xc(xc_code, rho_in, spin=0, relativity=0, deriv=1,
                omega=None, verbose=None):
        rho_arr = np.asarray(rho_in, dtype=float)
        if rho_arr.ndim > 1:
            rho_arr = rho_arr[0]
        rho_safe = np.maximum(rho_arr, 0.0)

        exc = np.asarray(xc_func(rho_safe, params), dtype=float)
        exc = np.where(np.isfinite(exc), exc, 0.0)
        exc = -np.abs(exc)

        vrho = None
        if deriv >= 1:
            dr = 1e-5 * np.maximum(rho_safe, 1e-10)
            exc_p = -np.abs(np.asarray(xc_func(rho_safe + dr, params), dtype=float))
            exc_m = -np.abs(np.asarray(xc_func(rho_safe - dr, params), dtype=float))
            dexc = (exc_p - exc_m) / (2.0 * dr)
            vrho = exc + rho_safe * dexc
            vrho = np.where(np.isfinite(vrho), vrho, 0.0)

        return exc, (vrho, None, None, None), None, None
    return eval_xc


basis = '6-31g'
bond_lengths = np.linspace(0.5, 3.0, 12)
params = xc_energy.__defaults__[0]
eval_xc_fn = build_eval_xc(xc_energy, params)

print('=' * 80)
print('H2 DISSOCIATION CURVE — XC FUNCTIONAL SANITY CHECK')
print('=' * 80)
print(f'Functional: exchange = p[0]*rho^p[1], correlation = (p[2]+p[3])*log(rho)')
print(f'Params: {params}')
print(f'Basis: {basis}')
print()

# Header
print(f'{"R(A)":>6}  {"E_FCI":>11}  {"E_LDA":>11}  {"E_custom":>11}  '
      f'{"N_elec":>7}  {"E_decomp":>10}  {"|dE|":>8}  {"conv":>4}')
print('-' * 80)

e_fci_all, e_lda_all, e_custom_all = [], [], []

for R in bond_lengths:
    mol = gto.M(atom=f'H 0 0 0; H 0 0 {R}', basis=basis,
                unit='Angstrom', verbose=0)

    # FCI
    mf_hf = scf.RHF(mol)
    mf_hf.verbose = 0
    mf_hf.kernel()
    ci = fci.FCI(mol, mf_hf.mo_coeff)
    ci.verbose = 0
    e_fci, _ = ci.kernel()

    # LDA
    mf_lda = dft.RKS(mol)
    mf_lda.xc = 'lda,vwn'
    mf_lda.grids.level = 3
    mf_lda.verbose = 0
    mf_lda.kernel()

    # Custom XC
    mf_c = dft.RKS(mol)
    mf_c.xc = 'lda,vwn'
    mf_c.grids.level = 3
    mf_c.max_cycle = 150
    mf_c.conv_tol = 1e-6
    mf_c.verbose = 0
    mf_c._numint = dft_numint.NumInt()
    libxc.define_xc_(mf_c._numint, eval_xc_fn, xctype='LDA')
    mf_c.kernel()

    # Checks
    dm = mf_c.make_rdm1()
    grids = mf_c.grids
    ao = dft_numint.eval_ao(mol, grids.coords)
    rho = dft_numint.eval_rho(mol, ao, dm)
    w = grids.weights
    n_elec = np.dot(rho, w)

    exc_grid, _, _, _ = eval_xc_fn(None, rho)
    E_xc = np.dot(exc_grid * rho, w)
    V_nn = mol.energy_nuc()
    T_s = np.einsum('ij,ji->', mol.intor('int1e_kin'), dm)
    V_ne = np.einsum('ij,ji->', mol.intor('int1e_nuc'), dm)
    E_J = 0.5 * np.einsum('ij,ji->', mf_c.get_j(dm=dm), dm)
    E_sum = T_s + V_ne + E_J + E_xc + V_nn
    decomp_err = abs(E_sum - mf_c.e_tot)

    conv = 'Y' if mf_c.converged else 'N'

    print(f'{R:6.3f}  {e_fci:11.6f}  {mf_lda.e_tot:11.6f}  {mf_c.e_tot:11.6f}  '
          f'{n_elec:7.4f}  {decomp_err:10.2e}  {abs(mf_c.e_tot - e_fci):8.4f}  {conv:>4}')

    e_fci_all.append(e_fci)
    e_lda_all.append(mf_lda.e_tot)
    e_custom_all.append(mf_c.e_tot)

e_fci_all = np.array(e_fci_all)
e_lda_all = np.array(e_lda_all)
e_custom_all = np.array(e_custom_all)

print('-' * 80)
rmse_lda = np.sqrt(np.mean((e_lda_all - e_fci_all)**2))
rmse_custom = np.sqrt(np.mean((e_custom_all - e_fci_all)**2))
print(f'\nRMSE vs FCI:  LDA = {rmse_lda:.6f} Ha    Custom = {rmse_custom:.6f} Ha')
