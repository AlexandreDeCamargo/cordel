"""Plot H2 dissociation curve: FCI vs candidate XC (energy only)."""
import numpy as np
import matplotlib.pyplot as plt
from pyscf import dft, fci, gto, scf
from pyscf.dft import libxc, numint as dft_numint

if not hasattr(np.linalg, 'linalg'):
    np.linalg.linalg = np.linalg


# ── Candidate functional (paste from optimize_xc.py output) ──────────
def xc_energy(rho, params):
    rho_safe = np.maximum(rho, 1e-30)
    exchange = -params[0] * rho_safe ** (params[1] + 1)
    rs = np.cbrt(rho_safe / (params[2] * np.pi + 1e-30))
    x = np.sqrt(np.abs(rs))
    ec = (
        params[3] * np.log1p(params[4] * x**2) +
        params[5] * np.arctan(params[6] * x) / (x + 1e-30) +
        params[7] * (x**2 / (1 + params[8] * x**2 + 1e-30)) +
        params[9] * rs
    )
    return exchange + ec * rho_safe


# ── Optimal params (paste from optimize_xc.py output) ────────────────
params_opt = np.array([0.1] * 10)  # <-- REPLACE with your optimized params


# ── eval_xc wrapper ──────────────────────────────────────────────────
def make_eval_xc(func, params):
    def _eval_xc(xc_code, rho_in, spin=0, relativity=0, deriv=1,
                 omega=None, verbose=None):
        rho_arr = np.asarray(rho_in, dtype=float)
        if rho_arr.ndim > 1:
            rho_arr = rho_arr[0]
        rho_safe = np.maximum(rho_arr, 0.0)

        exc = np.asarray(func(rho_safe, params), dtype=float)
        exc = np.where(np.isfinite(exc), exc, 0.0)
        exc = np.abs(exc)

        vxc_tuple = (None, None, None, None)
        if deriv >= 1:
            dr = 1e-5 * np.maximum(rho_safe, 1e-10)
            ep = func(rho_safe + dr, params)
            em = func(rho_safe - dr, params)
            dexc = np.where(np.isfinite(ep) & np.isfinite(em),
                            (ep - em) / (2.0 * dr), 0.0)
            vrho = exc + rho_safe * dexc
            vrho = np.where(np.isfinite(vrho), vrho, 0.0)
            vxc_tuple = (vrho, None, None, None)

        return exc, vxc_tuple, None, None
    return _eval_xc


# ── Compute PES ──────────────────────────────────────────────────────
bond_lengths = np.linspace(0.5, 3.0, 50)
basis = '6-31g'

e_fci, e_lda, e_fun = [], [], []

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

    # LDA
    mf = dft.RKS(mol)
    mf.xc = 'lda,vwn'
    mf.grids.level = 3
    mf.verbose = 0
    mf.kernel()
    e_lda.append(mf.e_tot)

    # Candidate XC
    mf = dft.RKS(mol)
    mf.xc = 'lda,vwn'
    mf.grids.level = 3
    mf.max_cycle = 150
    mf.conv_tol = 1e-6
    mf.verbose = 0
    mf._numint = dft_numint.NumInt()
    libxc.define_xc_(mf._numint, make_eval_xc(xc_energy, params_opt), xctype='LDA')
    mf.kernel()
    e_fun.append(mf.e_tot if np.isfinite(mf.e_tot) else np.nan)

    print(f'  R={R:.3f}  FCI={e_fci[-1]:.6f}  LDA={e_lda[-1]:.6f}  '
          f'Candidate={e_fun[-1]:.6f}')

# ── Plot ─────────────────────────────────────────────────────────────
e_fci_arr = np.array(e_fci)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), height_ratios=[3, 1],
                                sharex=True)

# Top: PES
ax1.plot(bond_lengths, e_fci, 'k-', lw=2.5, label='FCI (exact)')
ax1.plot(bond_lengths, e_lda, '-', lw=1.5, color='tab:blue', label='LDA (VWN)')
ax1.plot(bond_lengths, e_fun, 'r-', lw=2.0, label='Candidate XC')

ax1.set_ylabel('Total Energy (Hartree)', fontsize=13)
ax1.set_title('H$_2$ Dissociation — Energy Only', fontsize=14)
ax1.legend(fontsize=11, loc='lower right')
ax1.grid(True, alpha=0.3)

# Bottom: Error
ax2.axhline(0, color='k', lw=0.8)
ax2.plot(bond_lengths, np.array(e_lda) - e_fci_arr, '-', lw=1.5,
         color='tab:blue', label='LDA')
ax2.plot(bond_lengths, np.array(e_fun) - e_fci_arr, 'r-', lw=2.0,
         label='Candidate XC')

ax2.set_xlabel('Bond Length (Å)', fontsize=13)
ax2.set_ylabel('Error vs FCI (Hartree)', fontsize=13)
ax2.legend(fontsize=10, loc='upper left')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('h2_energy_comparison.png', dpi=150, bbox_inches='tight')
print(f'\nSaved: h2_energy_comparison.png')
plt.show()
