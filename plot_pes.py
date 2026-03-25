"""Plot H2 dissociation curve: FCI vs FunSearch XC vs standard functionals."""
import numpy as np
import matplotlib.pyplot as plt
from pyscf import dft, fci, gto, scf
from pyscf.dft import libxc, numint as dft_numint


# ------------------------------------------------------------------ #
# Best FunSearch functional (from results_xc/best_functions.py)
# ------------------------------------------------------------------ #
def xc_energy_funsearch(rho: np.ndarray, params: np.ndarray = np.array([-0.24424253, -0.034134787, -0.023695134, 0.0066635827])) -> np.ndarray:
    """Candidate exchange-correlation energy density as a function of density.

    Args:
        rho:    1-D array of non-negative electron density values at grid points.
        params: Free coefficients (max 4), optimised automatically each round.

    Returns:
        1-D array of same shape as rho.
        The absolute value is taken and sign forced negative externally,
        so focus on the magnitude — larger magnitude = stronger XC effect.

    Physical guidance:
        - The Dirac exchange scales as rho^(1/3).
        - Correlation corrections often use log(rho) or rho^small_power.
        - Use intermediate variables, np.where, np.log, np.exp, etc.
        - Combine multiple terms for flexibility.

    The default values shown here are the best found so far — build on them.
    """
    exchange = params[0] * rho ** params[1]
    correlation = params[2] * rho * np.log(np.maximum(rho, 1e-30)) + params[3]
    return exchange + correlation


def make_eval_xc(func, params):
    """Build a PySCF-compatible eval_xc from our functional."""
    def _eval_xc(xc_code, rho_in, spin=0, relativity=0, deriv=1,
                 omega=None, verbose=None):
        rho_arr = np.asarray(rho_in, dtype=float)
        if rho_arr.ndim > 1:
            rho_arr = rho_arr[0]
        rho_safe = np.maximum(rho_arr, 0.0)

        exc = np.asarray(func(rho_safe, params), dtype=float)
        exc = np.where(np.isfinite(exc), exc, 0.0)

        vxc_tuple = (None, None, None, None)
        if deriv >= 1:
            dr   = 1e-5 * np.maximum(rho_safe, 1e-10)
            ep   = func(rho_safe + dr, params)
            em   = func(rho_safe - dr, params)
            dexc = np.where(np.isfinite(ep) & np.isfinite(em),
                            (ep - em) / (2.0 * dr), 0.0)
            vrho = exc + rho_safe * dexc
            vrho = np.where(np.isfinite(vrho), vrho, 0.0)
            vxc_tuple = (vrho, None, None, None)

        return exc, vxc_tuple, None, None
    return _eval_xc


# ------------------------------------------------------------------ #
# Geometry range
# ------------------------------------------------------------------ #
bond_lengths = np.linspace(0.4, 4.0, 40)
basis = '6-31g'

# ------------------------------------------------------------------ #
# Compute energies
# ------------------------------------------------------------------ #
e_fci   = []
e_hf    = []
e_lda   = []
e_pbe   = []
e_b3lyp = []
e_fun   = []  # FunSearch

print('Computing PES curves...')
for i, R in enumerate(bond_lengths):
    mol = gto.M(atom=f'H 0 0 0; H 0 0 {R}', basis=basis,
                unit='Angstrom', verbose=0)

    # --- HF ---
    mf_hf = scf.RHF(mol)
    mf_hf.verbose = 0
    mf_hf.kernel()
    e_hf.append(mf_hf.e_tot)

    # --- FCI ---
    ci = fci.FCI(mol, mf_hf.mo_coeff)
    ci.verbose = 0
    e, _ = ci.kernel()
    e_fci.append(e)

    # --- LDA ---
    mf = dft.RKS(mol)
    mf.xc = 'lda,vwn'
    mf.grids.level = 3
    mf.verbose = 0
    mf.kernel()
    e_lda.append(mf.e_tot)

    # --- PBE ---
    mf = dft.RKS(mol)
    mf.xc = 'pbe'
    mf.grids.level = 3
    mf.verbose = 0
    mf.kernel()
    e_pbe.append(mf.e_tot)

    # --- B3LYP ---
    mf = dft.RKS(mol)
    mf.xc = 'b3lyp'
    mf.grids.level = 3
    mf.verbose = 0
    mf.kernel()
    e_b3lyp.append(mf.e_tot)

    # --- FunSearch XC ---
    mf = dft.RKS(mol)
    mf.xc = 'lda,vwn'
    mf.grids.level = 3
    mf.max_cycle = 150
    mf.conv_tol = 1e-6
    mf.verbose = 0
    mf._numint = dft_numint.NumInt()
    libxc.define_xc_(mf._numint,
                     make_eval_xc(xc_energy_funsearch,
                                  xc_energy_funsearch.__defaults__[0]),
                     xctype='LDA')
    mf.kernel()
    e_fun.append(mf.e_tot if np.isfinite(mf.e_tot) else np.nan)

    print(f'  R={R:.3f} Å  FCI={e_fci[-1]:.6f}  FunSearch={e_fun[-1]:.6f}')

# ------------------------------------------------------------------ #
# Plot
# ------------------------------------------------------------------ #
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), height_ratios=[3, 1],
                                sharex=True)

# --- Top panel: PES curves ---
ax1.plot(bond_lengths, e_fci,   'k-',  lw=2.5, label='FCI (exact)')
ax1.plot(bond_lengths, e_hf,    '--',  lw=1.5, color='gray', label='HF')
ax1.plot(bond_lengths, e_lda,   '-',   lw=1.5, color='tab:blue', label='LDA (VWN)')
ax1.plot(bond_lengths, e_pbe,   '-',   lw=1.5, color='tab:green', label='PBE')
ax1.plot(bond_lengths, e_b3lyp, '-',   lw=1.5, color='tab:orange', label='B3LYP')
ax1.plot(bond_lengths, e_fun,   'r-',  lw=2.0, label='FunSearch XC')

ax1.set_ylabel('Total Energy (Hartree)', fontsize=13)
ax1.set_title('H$_2$ Dissociation Curve (6-31g basis)', fontsize=14)
ax1.legend(fontsize=11, loc='lower right')
ax1.grid(True, alpha=0.3)

# --- Bottom panel: Error vs FCI ---
e_fci_arr = np.array(e_fci)
ax2.axhline(0, color='k', lw=0.8)
ax2.plot(bond_lengths, np.array(e_hf)    - e_fci_arr, '--', lw=1.5, color='gray', label='HF')
ax2.plot(bond_lengths, np.array(e_lda)   - e_fci_arr, '-',  lw=1.5, color='tab:blue', label='LDA')
ax2.plot(bond_lengths, np.array(e_pbe)   - e_fci_arr, '-',  lw=1.5, color='tab:green', label='PBE')
ax2.plot(bond_lengths, np.array(e_b3lyp) - e_fci_arr, '-',  lw=1.5, color='tab:orange', label='B3LYP')
ax2.plot(bond_lengths, np.array(e_fun)   - e_fci_arr, 'r-', lw=2.0, label='FunSearch XC')

ax2.set_xlabel('Bond Length (Å)', fontsize=13)
ax2.set_ylabel('Error vs FCI (Hartree)', fontsize=13)
ax2.legend(fontsize=10, loc='upper left')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('h2_pes_comparison.png', dpi=150, bbox_inches='tight')
plt.savefig('h2_pes_comparison.pdf', bbox_inches='tight')
print(f'\nSaved: h2_pes_comparison.png / .pdf')
plt.show()
