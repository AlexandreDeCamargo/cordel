"""Plot H2 dissociation curve: FCI vs FunSearch XC vs standard functionals."""
import sys
import re
import glob
import numpy as np
import matplotlib.pyplot as plt
from pyscf import dft, fci, gto, scf
from pyscf.dft import libxc, numint as dft_numint


# ------------------------------------------------------------------ #
# Load best FunSearch functional from results file
# ------------------------------------------------------------------ #
def load_best_function(results_dir='results_xc'):
    """Parse the latest best_functions file for rank 1 function and params."""
    files = sorted(glob.glob(f'{results_dir}/best_functions_*.py'))
    if not files:
        print(f'No best_functions files found in {results_dir}/')
        sys.exit(1)
    path = files[-1]
    print(f'Loading from: {path}')

    with open(path) as f:
        text = f.read()

    # Find rank 1 block
    blocks = re.split(r'# Rank \d+', text)
    if len(blocks) < 2:
        print('Could not find Rank 1 in file')
        sys.exit(1)
    rank1_block = blocks[1]

    # Extract params_opt
    params_match = re.search(r'# params_opt = \[(.+)\]', rank1_block)
    if params_match:
        params = np.array([float(x) for x in params_match.group(1).split(',')])
    else:
        params = np.ones(10)
        print('WARNING: No params_opt found, using default [1.0]*10')

    #params = [-0.59887600,0.16348970, -0.00396670, 0.19285327, 0.42286841, 0.05068748, 0.26473447, 0.83460670, -0.30222735, 0.60040117]

    # Extract full function definition (from def to next # Rank or end of file)
    func_match = re.search(r'(def xc_energy\(.*?\n(?:(?!# Rank).*\n)*)',
                           rank1_block)
    if not func_match:
        print('Could not extract function')
        sys.exit(1)

    func_code = func_match.group(1).rstrip()
    ns = {'np': np}
    exec(func_code, ns)
    return ns['xc_energy'], params, path


xc_func, params_opt, source_path = load_best_function()
print(f'  params_opt = {params_opt}')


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
bond_lengths = np.linspace(0.5, 3.0, 50)
basis = '6-31g'

# ------------------------------------------------------------------ #
# Compute energies
# ------------------------------------------------------------------ #
e_fci   = []
e_hf    = []
e_lda   = []
e_pbe   = []
e_b3lyp = []
e_fun   = []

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
                     make_eval_xc(xc_func, params_opt),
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
