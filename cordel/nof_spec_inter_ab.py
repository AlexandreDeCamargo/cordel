import numpy as np


def _predict(g_func, params, a, b, c, s, live):
    with np.errstate(all='ignore'):
        out = g_func(a, b, c, s, np.asarray(params, dtype=np.float64))
    if not isinstance(out, (tuple, list)) or len(out) != 3:
        raise ValueError('expected a tuple of three arrays')
    cols = []
    for v in out:
        v = np.asarray(v, dtype=np.float64) * np.ones_like(a)
        if v.shape != a.shape or not np.all(np.isfinite(v[live])):
            raise ValueError('non-finite or mis-shaped output')
        cols.append(np.where(np.isfinite(v), v, 0.0))
    return np.column_stack(cols)


def _bound_residual(pred, a, b):
    ab = a * b
    upper = 4.0 * ab + 2.0 * pred[:, 0]
    lower = -2.0 * ab + 2.0 * pred[:, 1]
    v1 = np.maximum(np.abs(lower) - upper, 0.0)
    v2 = np.maximum(np.abs(pred[:, 2]) - np.sqrt(np.maximum(ab, 0.0)), 0.0)
    return float(np.mean(v1 ** 2 + v2 ** 2))


def _rows(g_func, params, feats):
    with np.errstate(all='ignore'):
        out = g_func(feats[:, 0], feats[:, 1], feats[:, 2], feats[:, 3],
                     np.asarray(params, dtype=np.float64))
    return np.column_stack([np.asarray(v, dtype=np.float64)
                            * np.ones(len(feats)) for v in out])


def _rdm2_batch(n_data, pred, pair_ids, ls, geo, norb):
    idx = np.arange(norb)
    p_, q_ = pair_ids // norb, pair_ids % norb
    dj, dk, dl = pred[:, 0], pred[:, 1], pred[:, 2] * ls
    ngeo = n_data.shape[0]
    out = np.zeros((ngeo, norb, norb, norb, norb), dtype=np.float64)
    pp, rr = idx[:, None], idx[None, :]
    out[:, pp, pp, rr, rr] = n_data[:, :, None] * n_data[:, None, :]
    out[:, pp, rr, rr, pp] -= 0.5 * (n_data[:, :, None] * n_data[:, None, :])
    out[:, idx, idx, idx, idx] += 2.0 * (n_data / 2.0) * (1.0 - n_data / 2.0)
    for x, y in ((p_, q_), (q_, p_)):
        np.add.at(out, (geo, x, x, y, y), 2.0 * dj)
        np.add.at(out, (geo, x, y, y, x), 2.0 * dk)
        np.add.at(out, (geo, x, y, x, y), 2.0 * dl)
    return out


def _dmat(batch, norb):
    ngeo = batch.shape[0]
    m = batch.transpose(0, 1, 3, 2, 4).reshape(ngeo, norb * norb, norb * norb)
    return 0.5 * (m + m.transpose(0, 2, 1))


def _rdm2(n_data, pred, pair_ids, ls, geo, norb):
    yield from _rdm2_batch(n_data, pred, pair_ids, ls, geo, norb)


def _min_eig_blocks(D, norb):
    idx = np.arange(norb)
    diag = idx * norb + idx
    p, r = np.triu_indices(norb, 1)
    i1, i2 = p * norb + r, r * norb + p
    lam_l = np.linalg.eigvalsh(D[:, diag[:, None], diag[None, :]]).min(axis=1)
    a, d, b = D[:, i1, i1], D[:, i2, i2], D[:, i1, i2]
    lam_2 = 0.5 * ((a + d) - np.sqrt((a - d) ** 2 + 4.0 * b * b))
    return np.minimum(lam_l, lam_2.min(axis=1))


def _nrep(g_func, params, nrep, tol_override=None, trace_tol=None):
    trace_err, lam, bad, bad_tr = 0.0, 0.0, False, False
    for info in nrep:
        n_data = np.asarray(info['n_data'], dtype=np.float64)
        feats = np.asarray(info['features'], dtype=np.float64)
        pair_ids = np.asarray(info['pair_ids'], dtype=np.int64)
        ls = np.asarray(info['ls_sign'], dtype=np.float64)
        geo = np.asarray(info['geo'], dtype=np.int64)
        ngeo, norb = n_data.shape
        try:
            sub = _rows(g_func, params, feats)
        except Exception:
            return np.inf, np.inf, True, True
        ok = np.all(np.isfinite(sub), axis=1)
        nelec = float(np.round(n_data[0].sum()))
        target = nelec * (nelec - 1.0)
        tol = (float(tol_override) if tol_override is not None
               else max(1e-6, 1e-3 * abs(float(info.get('sdp_floor', 0.0)))))
        batch = _rdm2_batch(n_data, sub[ok], pair_ids[ok], ls[ok], geo[ok], norb)
        tr_dev = np.einsum('gppqq->g', batch) - target
        te = float(np.sum(tr_dev ** 2))
        if trace_tol is not None:
            bad_tr = bad_tr or float(np.abs(tr_dev).max()) > float(trace_tol)
        w = _min_eig_blocks(_dmat(batch, norb), norb)
        lm = float(np.maximum(-w, 0.0).sum())
        worst = float((-w).max())
        bad = bad or worst > tol
        trace_err += te / ngeo
        lam += lm / ngeo
    return trace_err / len(nrep), lam / len(nrep), bad, bad_tr


def _lam_residual(g_func, params, nrep):
    total = 0.0
    for info in nrep:
        n_data = np.asarray(info['n_data'], dtype=np.float64)
        feats = np.asarray(info['features'], dtype=np.float64)
        pair_ids = np.asarray(info['pair_ids'], dtype=np.int64)
        ls = np.asarray(info['ls_sign'], dtype=np.float64)
        geo = np.asarray(info['geo'], dtype=np.int64)
        ngeo, norb = n_data.shape
        try:
            sub = _rows(g_func, params, feats)
        except Exception:
            return np.inf
        ok = np.all(np.isfinite(sub), axis=1)
        tol = max(1e-6, 1e-3 * abs(float(info.get('sdp_floor', 0.0))))
        w = _min_eig_blocks(_dmat(_rdm2_batch(n_data, sub[ok], pair_ids[ok],
                                             ls[ok], geo[ok], norb), norb), norb) + tol
        acc = float(np.maximum(-w, 0.0).sum())
        total += acc / ngeo
    return total / len(nrep)


def _snap(params, tol=5e-3, max_denom=4):
    out = []
    for v in params:
        v = float(v)
        hit = v
        for d in range(1, max_denom + 1):
            c = round(v * d) / d
            if abs(c - v) <= tol:
                hit = c
                break
        out.append(hit)
    return np.asarray(out, dtype=np.float64)


def _errors(pred, targets, scales, masks):
    return np.array([np.mean(np.abs(pred[m] - targets[m]), axis=0) / s
                     for m, s in zip(masks, scales)])


def _violation(pred, a, b, masks):
    return float(np.mean([_bound_residual(pred[m], a[m], b[m]) for m in masks]))


def _total_errors(pred, data, geo_masks, e_scales):
    ints = data['jkl_int']
    contrib = 2.0 * (pred[:, 0] * ints[:, 0] + pred[:, 1] * ints[:, 1]
                     + pred[:, 2] * data['sign'] * ints[:, 2])
    e_pred = data['e_base'] + np.bincount(data['geo'], weights=contrib,
                                          minlength=len(data['e_base']))
    return np.array([np.mean(np.abs(e_pred[m] - data['e_fci'][m])) / s
                     for m, s in zip(geo_masks, e_scales)])


def _used_params(g_func, params, a, b, c, s, live, pred):
    used = []
    for i in range(len(params)):
        q = np.array(params, dtype=np.float64)
        q[i] += 1.0
        try:
            used.append(not np.allclose(_predict(g_func, q, a, b, c, s, live), pred))
        except Exception:
            used.append(True)
    return used


@cordel.run
def evaluate(g_func, data: dict) -> tuple:
    from scipy.optimize import minimize

    params_init = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    penalty_w = 10.0
    trace_w = 0.3
    lam_w = 0.3
    psd_w = 100.0
    snap_slack = 0.01
    n_restarts = 16
    energy_w = float(data.get('energy_w', 1.0))
    full_d = bool(data.get('full_d', False))
    soft_d = bool(data.get('soft_d', False))
    psd_polish_on = bool(data.get('psd_polish', False))
    energy_gate = bool(data.get('energy_gate', False))
    d_tol = data.get('d_tol')
    trace_tol = data.get('trace_tol')
    powell = {'maxiter': 4000, 'xtol': 1e-8, 'ftol': 1e-8}
    psd_polish = {'maxiter': 200, 'xtol': 1e-6, 'ftol': 1e-6}

    feats = np.asarray(data['features'], dtype=np.float64)
    targets = np.asarray(data['targets'], dtype=np.float64)
    scales = np.asarray(data['scales'], dtype=np.float64)
    system = np.asarray(data['system'])
    a, b, c, s = feats[:, 0], feats[:, 1], feats[:, 2], feats[:, 3]
    live = np.asarray(data['live'], dtype=bool)
    row_masks = [(system == k) & live for k in range(len(scales))]
    same_masks = [m & (s > 0.5) for m in row_masks]
    inter_masks = [m & (s <= 0.5) for m in row_masks]
    inter_scales = np.array([[float(np.mean(np.abs(targets[m][:, k]))) if m.any() else 0.0
                              for k in range(3)] for m in inter_masks])
    inter_scales = np.maximum(inter_scales, 1e-2 * inter_scales.max(axis=1, keepdims=True))
    geo_masks = [np.asarray(data['geo_system']) == k for k in range(len(scales))]
    e_scales = [np.mean(np.abs(data['e_base'][m] - data['e_fci'][m])) for m in geo_masks]

    nrep = data.get('nrep')
    if energy_gate:
        _ab0 = np.maximum(a * b, 0.0)
        _p5 = np.column_stack([np.where(s > 0.5, -2.0 * _ab0, 0.0),
                               np.where(s > 0.5, _ab0, 0.0),
                               np.where(s > 0.5, np.sqrt(_ab0), 0.0)])
        e_ref = float(np.mean(_total_errors(_p5, data, geo_masks, e_scales)))
    else:
        e_ref = np.inf
    rng = np.random.default_rng(0)

    def loss(p):
        p = np.clip(p, -1e4, 1e4)
        try:
            pred = _predict(g_func, p, a, b, c, s, live)
        except ValueError:
            return 1e10
        err = float(np.mean(_errors(pred, targets, scales, same_masks)))
        err += float(np.mean(_errors(pred, targets, inter_scales, inter_masks)))
        total = float(np.mean(_total_errors(pred, data, geo_masks, e_scales)))
        val = err + energy_w * total + penalty_w * _violation(pred, a, b, row_masks)
        if full_d and nrep:
            val += psd_w * _lam_residual(g_func, p, nrep)
        return val

    best = None
    for k in range(n_restarts):
        p_init = params_init if k == 0 else rng.normal(0.0, 0.5, size=len(params_init))
        opt = minimize(loss, p_init, method='Powell', options=powell)
        if best is None or opt.fun < best.fun:
            best = opt
    polish = minimize(loss, best.x, method='Powell', options=powell)
    if polish.fun < best.fun:
        best = polish
    if nrep and psd_polish_on:
        obj = (loss if full_d else
               (lambda q: loss(q) + psd_w * _lam_residual(g_func, q, nrep)))
        best = minimize(obj, best.x, method='Powell', options=psd_polish)
    params_opt = np.clip(best.x, -1e4, 1e4)
    snapped = _snap(params_opt)
    if not np.array_equal(snapped, params_opt):
        base = loss(params_opt)
        if loss(snapped) <= base + snap_slack * abs(base):
            params_opt = snapped

    pred = _predict(g_func, params_opt, a, b, c, s, live)
    per_block = _errors(pred, targets, scales, same_masks)
    per_inter = _errors(pred, targets, inter_scales, inter_masks)
    totals = _total_errors(pred, data, geo_masks, e_scales)
    err = float(np.mean(per_block)) + float(np.mean(per_inter))
    viol = _violation(pred, a, b, row_masks)
    tr_err, lam, bad, bad_tr = (_nrep(g_func, params_opt, nrep, d_tol, trace_tol)
                                if nrep else (0.0, 0.0, False, False))
    e_err = float(np.mean(totals))
    score = -(err + energy_w * e_err + penalty_w * viol
              + trace_w * tr_err + lam_w * lam)
    over_energy = e_err > e_ref
    if bad and not soft_d:
        score = -np.inf
    if bad_tr:
        score = -np.inf
    if over_energy:
        score = -np.inf
    used = _used_params(g_func, params_opt, a, b, c, s, live, pred)

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    lists = ['[' + ', '.join(f'{v:.4f}' for v in row) + ']' for row in per_block]
    if len(lists) == 1:
        blocks = f'output errors (s = 1 rows)={lists[0]}  total error={totals[0]:.4f}'
    else:
        blocks = 'per dataset, output errors (s = 1 rows) and total error: ' + '  '.join(
            f'{i + 1} {row} {t:.4f}' for i, (row, t) in enumerate(zip(lists, totals)))
    print(f'  [result] rel_err={err:.6f}  {blocks}  '
          f'bound_viol={viol:.4e}  trace_err={tr_err:.3e}  neg_eig={lam:.3e}  score={score:.6f}  p*=[{p_str}]  iters={best.nit}')
    fitted = ', '.join(f'{v:.4g}' if u else 'unused' for v, u in zip(params_opt, used))
    feedback = (f'score={score:.4g}  {blocks}  '
                f'inequality penalty={viol:.2g}  negative eigenvalue={lam:.2g}'
                f'{"  WARNING: D not positive semidefinite" if bad and soft_d else ""}'
                f'{"  REJECTED: D not positive semidefinite" if bad and not soft_d else ""}'
                f'{"  REJECTED: trace of the 2-RDM off N(N-1) by more than %g" % trace_tol if bad_tr else ""}'
                f'{"  REJECTED: energy above the PNOF5 baseline" if over_energy else ""}  '
                f'fitted params=[{fitted}]')
    return score, {'params_opt': params_opt.tolist(), 'rel_err': err,
                   'per_block': per_block.tolist(), 'total_error': totals.tolist(),
                   'bound_viol': viol, 'trace_err': tr_err, 'neg_eig': lam,
                   'feedback': feedback}


@cordel.evolve
def g(a: np.ndarray, b: np.ndarray, c: np.ndarray, s: np.ndarray,
      params: np.ndarray) -> tuple:
    return (params[0] * a, params[1] * b, params[2] * (a + b))
