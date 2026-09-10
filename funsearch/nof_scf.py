import os

import numpy as np

RDM2_TRUNCATION_TOL = 1e-10
DEGENERACY_RTOL = 1e-5
GAUGE_TOL = 1e-8


def _linear_h_chain(n_atoms, spacing):
    center = 0.5 * (n_atoms - 1)
    return '\n'.join(f'H  0.000000  0.000000  {(i - center) * spacing:.6f}'
                     for i in range(n_atoms))


def _two_h2(bond, separation):
    x, z = 0.5 * bond, 0.5 * separation
    return (f'H  {-x}  0.000000  {-z}\nH  {x}  0.000000  {-z}\n'
            f'H  {-x}  0.000000  {z}\nH  {x}  0.000000  {z}')


GEOMETRIES = {
    'H4_linear': lambda r: _linear_h_chain(4, r),
    'H4_2H2': lambda r: _two_h2(r, 8.0),
    'H6_linear': lambda r: _linear_h_chain(6, r),
    'H2': lambda r: f'H  0.000000  0.000000  0.000000\nH  0.000000  0.000000  {r:.6f}',
}


def _perm_sign(seq):
    s = 1
    for a in range(len(seq)):
        for b in range(a + 1, len(seq)):
            if seq[a] > seq[b]:
                s = -s
    return s


def _mutual_information(ci, norb, nelec):
    from pyscf.fci import cistring

    na, nb = nelec
    occ_a = cistring.gen_occslst(range(norb), na)
    occ_b = cistring.gen_occslst(range(norb), nb)
    masks, amps = [], []
    for ia, oa in enumerate(occ_a):
        for ib, ob in enumerate(occ_b):
            c = ci[ia, ib]
            if abs(c) < 1e-14:
                continue
            m = 0
            for o in oa:
                m |= 1 << int(o)
            for o in ob:
                m |= 1 << (norb + int(o))
            masks.append(m)
            amps.append(c)
    ltot = 2 * norb
    occlists = [[m for m in range(ltot) if (mask >> m) & 1] for mask in masks]

    def _ent(a_modes):
        b_modes = [m for m in range(ltot) if m not in a_modes]
        posn = {m: k for k, m in enumerate(list(a_modes) + b_modes)}
        bmap, rows = {}, []
        for mask, occ, c in zip(masks, occlists, amps):
            sgn = _perm_sign([posn[m] for m in occ])
            aidx = sum(1 << k for k, m in enumerate(a_modes) if (mask >> m) & 1)
            bkey = tuple((mask >> m) & 1 for m in b_modes)
            bmap.setdefault(bkey, len(bmap))
            rows.append((aidx, bmap[bkey], sgn * c))
        mat = np.zeros((2 ** len(a_modes), len(bmap)))
        for ai, bi, val in rows:
            mat[ai, bi] += val
        w = np.linalg.eigvalsh(mat @ mat.T)
        w = w[w > 1e-12]
        return float(-np.sum(w * np.log(w)))

    s1 = [_ent([p, norb + p]) for p in range(norb)]
    info = np.zeros((norb, norb))
    for p in range(norb):
        for q in range(p + 1, norb):
            info[p, q] = info[q, p] = (
                s1[p] + s1[q] - _ent([p, norb + p, q, norb + q]))
    return info


def _max_degeneracy(occ):
    order = np.sort(occ)[::-1]
    gaps = np.abs(np.diff(order)) / np.maximum(np.abs(order[:-1]), 1e-12)
    return float(gaps.min()) if gaps.size else np.inf


def _degenerate_blocks(occ, rtol):
    order = np.argsort(-occ)
    blocks, cur = [], [int(order[0])]
    for p in order[1:]:
        p = int(p)
        if abs(occ[p] - occ[cur[0]]) <= rtol * max(abs(occ[cur[0]]), 1e-12):
            cur.append(p)
        else:
            blocks.append(cur)
            cur = [p]
    blocks.append(cur)
    return [b for b in blocks if len(b) > 1]


def _gauge_sensitivity(rdm2, blocks, rng, trials=3):
    norb = rdm2.shape[0]
    worst = 0.0
    for _ in range(trials):
        rot = np.eye(norb)
        for b in blocks:
            q, _ = np.linalg.qr(rng.normal(size=(len(b), len(b))))
            rot[np.ix_(b, b)] = q
        moved = np.einsum('pi,qj,rk,sl,pqrs->ijkl', rot, rot, rot, rot, rdm2, optimize=True)
        worst = max(worst, float(np.abs(moved - rdm2).max()))
    return worst


def no_integrals(mol, c_no):
    from pyscf import ao2mo
    norb = c_no.shape[1]
    return {
        'h1': c_no.T @ mol.intor('int1e_kin') @ c_no + c_no.T @ mol.intor('int1e_nuc') @ c_no,
        'eri': ao2mo.restore(1, ao2mo.kernel(mol, c_no), norb),
        'e_nuc': float(mol.energy_nuc()),
    }


def compute_scan(molecule='H4_linear', basis='6-31g', r_values=None,
                 use_mom=True, verbose=True, with_integrals=False):
    from pyscf import fci, gto, scf
    from pyscf.scf import addons as scf_addons
    from pyscf.tools import mo_mapping

    if molecule not in GEOMETRIES:
        raise ValueError(f'unknown molecule {molecule!r}; '
                         f'known: {sorted(GEOMETRIES)}')
    if r_values is None:
        r_values = np.linspace(0.5, 5.0, 100)
    r_values = np.asarray(r_values, dtype=np.float64)

    n_list, rdm_list, mi_list, e_list, int_list = [], [], [], [], []
    mol_prev = c_mo_prev = c_no_prev = None
    worst_degeneracy = np.inf
    worst_gauge, n_degenerate = 0.0, 0
    rng = np.random.default_rng(0)

    for idx, r in enumerate(r_values):
        mol = gto.Mole()
        mol.build(atom=GEOMETRIES[molecule](float(r)), unit='Angstrom',
                  charge=0, spin=0, basis=basis, verbose=0)

        if use_mom and mol_prev is not None:
            mo_init = scf_addons.project_mo_nr2nr(mol_prev, c_mo_prev, mol)
            occ_init = np.zeros(mo_init.shape[1])
            occ_init[:mol.nelec[0]] = 1.0
            mf = scf_addons.mom_occ(scf.RHF(mol), mo_init, occ_init)
        else:
            mf = scf.RHF(mol)
        mf.conv_tol = 1e-10
        mf.verbose = 0
        mf.kernel()

        cisolver = fci.FCI(mol, mf.mo_coeff)
        cisolver.conv_tol = 1e-12
        cisolver.max_cycle = 500
        cisolver.verbose = 0
        e_fci, fcivec = cisolver.kernel()

        norb = mf.mo_coeff.shape[1]
        nelec = mol.nelec
        rdm1_mo = cisolver.make_rdm1(fcivec, norb, nelec)
        rdm2_mo = cisolver.make_rdm2(fcivec, norb, nelec)

        occ_diag, u_diag = np.linalg.eigh(rdm1_mo)
        rdm2_no = np.einsum('pi,qj,rk,sl,pqrs->ijkl',
                            u_diag.conj(), u_diag, u_diag.conj(), u_diag,
                            rdm2_mo, optimize=True)
        rdm2_no[np.abs(rdm2_no) < RDM2_TRUNCATION_TOL] = 0.0
        c_no_diag = mf.mo_coeff @ u_diag

        if use_mom and c_no_prev is not None:
            s_ao = gto.intor_cross('int1e_ovlp', mol_prev, mol)
            s_no = c_no_prev.conj().T @ s_ao @ c_no_diag
            perm = np.array(mo_mapping.mo_1to1map(s_no), dtype=int)
            phase = np.sign(np.real(s_no[np.arange(len(perm)), perm]))
            phase[phase == 0] = 1.0
            c_no = c_no_diag[:, perm] * phase
            occ = occ_diag[perm]
            rdm2_no = (phase[:, None, None, None] *
                       phase[None, :, None, None] *
                       phase[None, None, :, None] *
                       phase[None, None, None, :]) * rdm2_no[np.ix_(perm, perm, perm, perm)]
            u_tr = u_diag[:, perm] * phase
        else:
            c_no, occ, u_tr = c_no_diag, occ_diag, u_diag

        worst_degeneracy = min(worst_degeneracy, _max_degeneracy(occ))
        blocks = _degenerate_blocks(occ, DEGENERACY_RTOL)
        if blocks:
            n_degenerate += 1
            worst_gauge = max(worst_gauge, _gauge_sensitivity(rdm2_no, blocks, rng))
            if worst_gauge > GAUGE_TOL:
                raise ValueError(
                    f'at R={r:.4f} A the occupations are degenerate and the natural-orbital '
                    f'2-RDM changes by up to {worst_gauge:.2e} under rotations inside the '
                    'degenerate blocks, so its elements are not well defined. This system '
                    'needs gauge-fixed data: pass a gauge-fixed scan with --nof-data-dir.')
        ci_final = fci.addons.transform_ci_for_orbital_rotation(
            fcivec, norb, nelec, u_tr)

        n_list.append(occ)
        rdm_list.append(rdm2_no)
        mi_list.append(_mutual_information(ci_final, norb, nelec))
        e_list.append(float(e_fci))
        if with_integrals:
            int_list.append(no_integrals(mol, c_no))
        mol_prev, c_mo_prev, c_no_prev = mol, mf.mo_coeff, c_no

        if verbose and (idx % 10 == 0 or idx == len(r_values) - 1):
            print(f'  R={r:.4f} A  E_FCI={e_fci:.8f} Ha  '
                  f'occ_max={occ.max():.6f}')

    if n_degenerate and verbose:
        print(f'  degenerate orbital blocks at {n_degenerate} geometries, but the 2-RDM is '
              f'invariant under rotations inside them (max change {worst_gauge:.1e}), '
              'so the scan is well defined')

    result = (np.clip(np.array(n_list), 0.0, 2.0), np.array(rdm_list),
              np.array(mi_list), r_values, np.array(e_list),
              worst_degeneracy)
    if with_integrals:
        return result + (int_list,)
    return result
