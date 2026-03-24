"""Quick test: run HF + FCI on H2, extract energy and density on a DFT grid."""
import numpy as np
from pyscf import dft, fci, gto, scf
from pyscf.dft import numint as dft_numint

# --- Build H2 at equilibrium ---
mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='6-31g', unit='Angstrom')

# --- HF + FCI (exact for H2) ---
mf = scf.RHF(mol).run()
ci = fci.FCI(mol, mf.mo_coeff)
e_fci, _ = ci.kernel()

print(f'HF  energy:  {mf.e_tot:.8f} Ha')
print(f'FCI energy:  {e_fci:.8f} Ha')
print(f'Correlation:  {e_fci - mf.e_tot:.8f} Ha')

# --- KS-DFT with LDA to get density on a grid ---
mf_ks = dft.RKS(mol)
mf_ks.xc = 'lda,vwn'
mf_ks.grids.level = 3
mf_ks.kernel()

print(f'\nKS-LDA energy: {mf_ks.e_tot:.8f} Ha')

# Density matrix and density on the quadrature grid
dm = mf_ks.make_rdm1()
grids = mf_ks.grids
ao = dft_numint.eval_ao(mol, grids.coords)
rho = dft_numint.eval_rho(mol, ao, dm)
weights = grids.weights

print(f'\nGrid points:   {len(rho)}')
print(f'N_electrons:   {np.dot(rho, weights):.6f}  (should be 2.0)')
print(f'rho min/max:   {rho.min():.6e}  /  {rho.max():.6e}')

# --- XC energy density from libxc ---
exc_lda, vxc, _, _ = dft.libxc.eval_xc('lda,vwn', rho)
E_xc = np.dot(exc_lda * rho, weights)

print(f'\nE_xc (LDA):    {E_xc:.8f} Ha')
print(f'exc shape:     {exc_lda.shape}')
print(f'exc min/max:   {exc_lda.min():.6e}  /  {exc_lda.max():.6e}')

# --- Energy decomposition ---
# KS total = T_s + V_ne + J + E_xc + V_nn
# where T_s = kinetic, V_ne = nuclear attraction, J = Coulomb, V_nn = nuclear repulsion
V_nn = mol.energy_nuc()
T_s = np.einsum('ij,ji->', mol.intor('int1e_kin'), dm)
V_ne = np.einsum('ij,ji->', mol.intor('int1e_nuc'), dm)
J = mf_ks.get_j(dm=dm)
E_J = 0.5 * np.einsum('ij,ji->', J, dm)

print(f'\n--- Energy decomposition (KS-LDA) ---')
print(f'T_s  (kinetic):       {T_s:.8f} Ha')
print(f'V_ne (nuc-elec):      {V_ne:.8f} Ha')
print(f'E_J  (Coulomb):       {E_J:.8f} Ha')
print(f'E_xc (xc):            {E_xc:.8f} Ha')
print(f'V_nn (nuc-nuc):       {V_nn:.8f} Ha')
print(f'Sum:                  {T_s + V_ne + E_J + E_xc + V_nn:.8f} Ha')
print(f'KS total:             {mf_ks.e_tot:.8f} Ha')
