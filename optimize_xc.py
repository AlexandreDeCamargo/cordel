"""Standalone optimizer for a candidate XC functional against FCI reference."""
import numpy as np
if not hasattr(np.linalg, 'linalg'):
    np.linalg.linalg = np.linalg
from pyscf import dft, gto, fci
from pyscf.dft import libxc, numint as dft_numint
from scipy.optimize import minimize


# ── Candidate functional ──────────────────────────────────────────────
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


# ── FCI reference ─────────────────────────────────────────────────────
def compute_fci_reference(bond_lengths, basis='6-31g'):
    e_ref, rho_ref, w_ref = [], [], []
    for R in bond_lengths:
        mol = gto.M(atom=f'H 0 0 0; H 0 0 {R}', basis=basis,
                     unit='Angstrom', verbose=0)
        mf_hf = mol.RHF().run()
        cisolver = fci.FCI(mf_hf)
        e_fci, ci_vec = cisolver.kernel()
        e_ref.append(e_fci)
        # FCI density on DFT grid
        mf_dft = dft.RKS(mol)
        mf_dft.grids.level = 3
        mf_dft.grids.build()
        dm_fci = cisolver.make_rdm1(ci_vec, mol.nao, mol.nelec)
        ao = dft_numint.eval_ao(mol, mf_dft.grids.coords)
        rho_fci = dft_numint.eval_rho(mol, ao, dm_fci)
        rho_ref.append(rho_fci)
        w_ref.append(mf_dft.grids.weights)
        print(f'  R={R:.3f} Å  →  E_FCI={e_fci:.6f} Ha')
    return np.array(e_ref), rho_ref, w_ref


# ── SCF with custom XC ───────────────────────────────────────────────
def run_scf(params, bond_lengths, basis, rho_ref, w_ref):
    def eval_xc(xc_code, rho_in, spin=0, relativity=0, deriv=1,
                omega=None, verbose=None):
        rho_arr = np.asarray(rho_in, dtype=float)
        if rho_arr.ndim > 1:
            rho_arr = rho_arr[0]
        rho_safe = np.maximum(rho_arr, 1e-30)

        exc = np.asarray(xc_energy(rho_safe, params), dtype=float)
        exc = np.where(np.isfinite(exc), exc, 0.0)
        # exc sign must be preserved (exchange is negative)

        vxc_tuple = (None, None, None, None)
        if deriv >= 1:
            dr = 1e-5 * np.maximum(rho_safe, 1e-10)
            ep = xc_energy(rho_safe + dr, params)
            em = xc_energy(rho_safe - dr, params)
            dexc = np.where(np.isfinite(ep) & np.isfinite(em),
                            (ep - em) / (2.0 * dr), 0.0)
            vrho = exc + rho_safe * dexc
            vrho = np.where(np.isfinite(vrho), vrho, 0.0)
            vxc_tuple = (vrho, None, None, None)

        return exc, vxc_tuple, None, None

    energies, rho_errs = [], []
    for idx, R in enumerate(bond_lengths):
        try:
            mol = gto.M(atom=f'H 0 0 0; H 0 0 {R}', basis=basis,
                         unit='Angstrom', verbose=0)
            mf = dft.RKS(mol)
            mf.xc = 'lda,vwn'
            mf.grids.level = 3
            mf.max_cycle = 150
            mf.conv_tol = 1e-6
            mf.verbose = 0
            mf._numint = dft_numint.NumInt()
            libxc.define_xc_(mf._numint, eval_xc, xctype='LDA')
            e = mf.kernel()
            if not np.isfinite(e):
                continue
            energies.append(float(e))
            dm = mf.make_rdm1()
            ao = dft_numint.eval_ao(mol, mf.grids.coords)
            rho_dft = dft_numint.eval_rho(mol, ao, dm)
            rf = rho_ref[idx]
            w = w_ref[idx]
            n = min(len(rho_dft), len(rf), len(w))
            diff = rho_dft[:n] - rf[:n]
            rho_errs.append(float(np.sqrt(np.dot(diff * diff, w[:n]))))
        except Exception as e:
            print(f'  SCF failed at R={R:.3f}: {e}')
            continue
    return energies, rho_errs


# ── Main ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    basis = '6-31g'
    bond_lengths = np.linspace(0.5, 3.0, 50)

    print('Computing FCI reference...')
    e_ref, rho_ref, w_ref = compute_fci_reference(bond_lengths, basis)

    p0 = np.array([0.1] * 10)

    # Wider initial simplex: each vertex shifts one axis by +0.5
    n = len(p0)
    initial_simplex = np.tile(p0, (n + 1, 1))
    for i in range(n):
        initial_simplex[i + 1, i] += 0.5

    iteration = [0]

    def loss(p):
        p = np.clip(p, -50.0, 50.0)
        energies, rho_errs = run_scf(p, bond_lengths, basis, rho_ref, w_ref)
        if len(energies) == 0:
            return 1e10
        e_arr = np.array(energies)
        e_ok = e_ref[:len(energies)]
        l_e = float(np.sqrt(np.mean((e_arr - e_ok) ** 2)))
        l_rho = float(np.mean(rho_errs)) if rho_errs else 0.0
        total = l_e + l_rho
        iteration[0] += 1
        if iteration[0] % 5 == 0:
            p_str = ', '.join(f'{v:.4f}' for v in p)
            print(f'  iter={iteration[0]:4d}  L_E={l_e:.6f}  L_rho={l_rho:.6f}  '
                  f'total={total:.6f}  p=[{p_str}]')
        return total

    print('\nOptimizing params (Nelder-Mead, wider simplex)...')
    opt = minimize(
        loss, p0, method='Nelder-Mead',
        options={
            'maxiter': 300,
            'xatol': 1e-3,
            'fatol': 1e-3,
            'initial_simplex': initial_simplex,
            'adaptive': True,
        },
    )

    params_opt = np.clip(opt.x, -50.0, 50.0)
    print(f'\n{"="*60}')
    print(f'Converged: {opt.success}  |  iters: {opt.nit}  |  loss: {opt.fun:.6f}')
    print(f'Optimal params:')
    for i, v in enumerate(params_opt):
        print(f'  params[{i}] = {v:.8f}')

    # Final evaluation
    energies, rho_errs = run_scf(params_opt, bond_lengths, basis, rho_ref, w_ref)
    e_arr = np.array(energies)
    e_ok = e_ref[:len(energies)]
    l_e = float(np.sqrt(np.mean((e_arr - e_ok) ** 2)))
    l_rho = float(np.mean(rho_errs)) if rho_errs else 0.0

    l_e_norm = l_e / np.mean(np.abs(e_ref))
    l_rho_norm = l_rho / 2
    score = -(l_e_norm + l_rho_norm)

    print(f'\nFinal:  L_E={l_e:.6f}  L_rho={l_rho:.6f}  score={score:.6f}')
    print(f'\nPES comparison:')
    for i, R in enumerate(bond_lengths[:len(energies)]):
        print(f'  R={R:.3f}  E_FCI={e_ref[i]:.6f}  E_DFT={energies[i]:.6f}  '
              f'ΔE={energies[i]-e_ref[i]:.6f}')
