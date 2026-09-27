import os

import numpy as np

RDM2_TRUNCATION_TOL = 1e-10
DEGENERACY_RTOL = 1e-5
GAUGE_RTOL = 1e-2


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
    'H4_rectangular': lambda r: _two_h2(r, 1.5 * r),
    'H6_linear': lambda r: _linear_h_chain(6, r),
    'H2': lambda r: f'H  0.000000  0.000000  0.000000\nH  0.000000  0.000000  {r:.6f}',
    'LiH': lambda r: f'Li  0.000000  0.000000  0.000000\nH   0.000000  0.000000  {r:.6f}',
    'N2': lambda r: f'N  0.000000  0.000000  0.000000\nN  0.000000  0.000000  {r:.6f}',
    'Li2': lambda r: f'Li  0.000000  0.000000  0.000000\nLi  0.000000  0.000000  {r:.6f}',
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
            blocks.append(sorted(cur))
            cur = [p]
    blocks.append(sorted(cur))
    return [b for b in blocks if len(b) > 1]


def _rotate(rdm2, v):
    return np.einsum('pi,qj,rk,sl,pqrs->ijkl', v, v, v, v, rdm2, optimize=True)


def _block_rotation(norb, blocks, rng):
    rot = np.eye(norb)
    for b in blocks:
        q, _ = np.linalg.qr(rng.normal(size=(len(b), len(b))))
        rot[np.ix_(b, b)] = q
    return rot


def _fitted_elements(rdm2, occ, live_tol):
    n = 0.5 * occ
    p, q = np.nonzero(np.sqrt(np.maximum(np.outer(n, n), 0.0)) > live_tol)
    return np.concatenate([rdm2[p, p, q, q], rdm2[p, q, q, p], rdm2[p, q, p, q]])


def _ao_atom(mol):
    out = np.empty(mol.nao, dtype=int)
    for a, sl in enumerate(mol.aoslice_by_atom()):
        out[sl[2]:sl[3]] = a
    return out


def _pm_gauge(c, blocks, s_ao, ao_atom, sweeps=40):
    nmo = c.shape[1]
    natom = int(ao_atom.max()) + 1
    v = np.eye(nmo)
    sc = s_ao @ c
    pop = np.empty((natom, nmo, nmo))
    for a in range(natom):
        sel = ao_atom == a
        m = c[sel].T @ sc[sel]
        pop[a] = 0.5 * (m + m.T)
    for blk in blocks:
        for _ in range(sweeps):
            shift = 0.0
            for x in range(len(blk)):
                for y in range(x + 1, len(blk)):
                    i, j = blk[x], blk[y]
                    qi, qj, qij = pop[:, i, i], pop[:, j, j], pop[:, i, j]
                    num = np.sum(qij * (qi - qj))
                    den = np.sum(qij ** 2 - 0.25 * (qi - qj) ** 2)
                    t = 0.25 * np.arctan2(num, -den)
                    if abs(t) < 1e-14:
                        continue
                    shift = max(shift, abs(t))
                    rot = np.eye(nmo)
                    rot[i, i] = rot[j, j] = np.cos(t)
                    rot[i, j], rot[j, i] = -np.sin(t), np.sin(t)
                    v = v @ rot
                    pop = np.einsum('ai,Aab,bj->Aij', rot, pop, rot, optimize=True)
            if shift < 1e-12:
                break
    eye = np.eye(nmo)
    for blk in blocks:
        cen = []
        for i in blk:
            q = np.abs(pop[:, i, i])
            cen.append(float((np.arange(natom) * q).sum() / max(q.sum(), 1e-300)))
        order = [blk[t] for t in np.argsort(cen)]
        if order != blk:
            perm = np.eye(nmo)
            for dst, src in zip(blk, order):
                perm[:, dst] = eye[:, src]
            v = v @ perm
    return v


def no_integrals(mol, c_no):
    from pyscf import ao2mo
    norb = c_no.shape[1]
    return {
        'h1': c_no.T @ mol.intor('int1e_kin') @ c_no + c_no.T @ mol.intor('int1e_nuc') @ c_no,
        'eri': ao2mo.restore(1, ao2mo.kernel(mol, c_no), norb),
        'e_nuc': float(mol.energy_nuc()),
    }


def _solve_doci(mol, mf, orbitals, mo_start):
    from pyscf import ao2mo
    from pyscf.fci import cistring
    from pyscf.mcscf import mc1step
    try:
        from pyscf.doci import doci_slow
    except ImportError as exc:
        raise ImportError(
            "method='doci' needs the PySCF DOCI extension:\n"
            '    pip install git+https://github.com/pyscf/doci') from exc

    norb = mf.mo_coeff.shape[1]
    nelec = mol.nelectron
    if nelec % 2:
        raise ValueError('DOCI is defined for an even electron count')

    if orbitals == 'oo':
        best = None
        starts = [mf.mo_coeff] if mo_start is None else [mo_start, mf.mo_coeff]
        for start_mo in starts:
            mc = mc1step.CASSCF(mf, norb, nelec)
            mc.fcisolver = doci_slow.DOCI(mol)
            mc.internal_rotation = True
            mc.conv_tol = 1e-12
            mc.max_cycle_macro = 500
            mc.verbose = 0
            res = mc.kernel(start_mo)
            if not mc.converged:
                print('  WARNING: oo-DOCI orbital optimisation did not converge')
            if best is None or res[0] < best[0]:
                best = (res[0], mc.mo_coeff.copy(), np.asarray(mc.ci).copy())
        energy, mo_coeff, vec = best
    elif orbitals == 'hf':
        mo_coeff = mf.mo_coeff
        h1 = mo_coeff.T @ mf.get_hcore() @ mo_coeff
        eri = ao2mo.restore(1, ao2mo.kernel(mol, mo_coeff), norb)
        energy, vec = doci_slow.kernel(h1, eri, norb, nelec, ecore=mol.energy_nuc())
    else:
        raise ValueError(f"doci_orbitals must be 'oo' or 'hf', got {orbitals!r}")

    rdm1_mo, rdm2_mo = doci_slow.make_rdm12(vec, norb, nelec)
    na = cistring.num_strings(norb, nelec // 2)
    civec = np.zeros((na, na))
    civec[np.arange(na), np.arange(na)] = np.asarray(vec).ravel()
    return float(energy), mo_coeff, civec, rdm1_mo, rdm2_mo


def compute_scan(molecule='H4_linear', basis='6-31g', r_values=None,
                 use_mom=True, verbose=True, with_integrals=False, live_tol=1e-3,
                 method='fci', doci_orbitals='oo'):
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
    mol_prev = c_mo_prev = c_no_prev = mo_opt_prev = None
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

        norb = mf.mo_coeff.shape[1]
        nelec = mol.nelec
        if method == 'doci':
            start = mo_opt_prev
            if start is not None and mol_prev is not None:
                start = scf_addons.project_mo_nr2nr(mol_prev, start, mol)
            e_fci, mo_basis, fcivec, rdm1_mo, rdm2_mo = _solve_doci(
                mol, mf, doci_orbitals, start)
            mo_opt_prev = mo_basis
        elif method == 'fci':
            cisolver = fci.FCI(mol, mf.mo_coeff)
            cisolver.conv_tol = 1e-12
            cisolver.max_cycle = 500
            cisolver.verbose = 0
            e_fci, fcivec = cisolver.kernel()
            mo_basis = mf.mo_coeff
            rdm1_mo = cisolver.make_rdm1(fcivec, norb, nelec)
            rdm2_mo = cisolver.make_rdm2(fcivec, norb, nelec)
        else:
            raise ValueError(f"method must be 'fci' or 'doci', got {method!r}")

        occ_diag, u_diag = np.linalg.eigh(rdm1_mo)
        rdm2_no = np.einsum('pi,qj,rk,sl,pqrs->ijkl',
                            u_diag.conj(), u_diag, u_diag.conj(), u_diag,
                            rdm2_mo, optimize=True)
        rdm2_no[np.abs(rdm2_no) < RDM2_TRUNCATION_TOL] = 0.0
        c_no_diag = mo_basis @ u_diag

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
        if blocks and method != 'doci':
            n_degenerate += 1
            s_ao, ao_atom = mol.intor('int1e_ovlp'), _ao_atom(mol)
            v = _pm_gauge(c_no, blocks, s_ao, ao_atom)
            fixed = _fitted_elements(_rotate(rdm2_no, v), occ, live_tol)
            for _ in range(3):
                rot = _block_rotation(norb, blocks, rng)
                alt = _fitted_elements(
                    _rotate(rdm2_no, rot @ _pm_gauge(c_no @ rot, blocks, s_ao, ao_atom)),
                    occ, live_tol)
                scale = max(float(np.mean(np.abs(fixed))), 1e-300)
                worst_gauge = max(worst_gauge,
                                  float(np.abs(alt - fixed).max()) / scale)
            if worst_gauge > GAUGE_RTOL:
                print(f'  WARNING: at R={r:.4f} A Pipek-Mezey does not pin down the '
                      f'natural orbitals inside the degenerate blocks: the fitted '
                      f'2-RDM elements change by {100 * worst_gauge:.1f}% of their own '
                      'magnitude between random starting rotations, so the targets in '
                      'those blocks are gauge dependent')
            c_no, u_tr = c_no @ v, u_tr @ v
            rdm2_no = _rotate(rdm2_no, v)
            occ = np.diag(u_tr.T @ rdm1_mo @ u_tr)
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
            print(f'  R={r:.4f} A  E_{method.upper()}={e_fci:.8f} Ha  '
                  f'occ_max={occ.max():.6f}')

    if n_degenerate and verbose:
        print(f'  degenerate orbital blocks at {n_degenerate} geometries, gauge fixed by '
              f'Pipek-Mezey localization inside them (the fitted 2-RDM elements agree to '
              f'{worst_gauge:.1e} between random starting rotations)')

    result = (np.clip(np.array(n_list), 0.0, 2.0), np.array(rdm_list),
              np.array(mi_list), r_values, np.array(e_list),
              worst_degeneracy)
    if with_integrals:
        return result + (int_list,)
    return result
