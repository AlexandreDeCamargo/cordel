import numpy as np


def _predict(g_func, params, a, b):
    out = g_func(a, b, np.asarray(params, dtype=np.float64))
    if not isinstance(out, (tuple, list)) or len(out) != 3:
        raise ValueError('expected a tuple of three arrays')
    cols = []
    for v in out:
        v = np.asarray(v, dtype=np.float64) * np.ones_like(a)
        if v.shape != a.shape or not np.all(np.isfinite(v)):
            raise ValueError('non-finite or mis-shaped output')
        cols.append(v)
    return np.column_stack(cols)


def _bound_residual(pred, a, b):
    ab = a * b
    upper = 4.0 * ab + 2.0 * pred[:, 0]
    lower = -2.0 * ab + 2.0 * pred[:, 1]
    v1 = np.maximum(np.abs(lower) - upper, 0.0)
    v2 = np.maximum(np.abs(pred[:, 2]) - np.sqrt(np.maximum(ab, 0.0)), 0.0)
    return float(np.mean(v1 ** 2 + v2 ** 2))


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


def _nrep(g_func, params, nrep, tol_override=None):
    trace_err, lam, bad = 0.0, 0.0, False
    for info in nrep:
        n_data = np.asarray(info['n_data'], dtype=np.float64)
        feats = np.asarray(info['features'], dtype=np.float64)
        pair_ids = np.asarray(info['pair_ids'], dtype=np.int64)
        ls = np.asarray(info['ls_sign'], dtype=np.float64)
        geo = np.asarray(info['geo'], dtype=np.int64)
        ngeo, norb = n_data.shape
        try:
            out = g_func(feats[:, 0], feats[:, 1],
                         np.asarray(params, dtype=np.float64))
            sub = np.column_stack([np.asarray(v, dtype=np.float64)
                                   * np.ones(len(feats)) for v in out])
        except Exception:
            return np.inf, np.inf, True
        ok = np.all(np.isfinite(sub), axis=1)
        nelec = float(np.round(n_data[0].sum()))
        target = nelec * (nelec - 1.0)
        tol = (float(tol_override) if tol_override is not None
               else max(1e-6, 1e-3 * abs(float(info.get('sdp_floor', 0.0)))))
        batch = _rdm2_batch(n_data, sub[ok], pair_ids[ok], ls[ok], geo[ok], norb)
        te = float(np.sum((np.einsum('gppqq->g', batch) - target) ** 2))
        w = np.linalg.eigvalsh(_dmat(batch, norb)).min(axis=1)
        lm = float(np.maximum(-w, 0.0).sum())
        worst = float((-w).max())
        bad = bad or worst > tol
        trace_err += te / ngeo
        lam += lm / ngeo
    return trace_err / len(nrep), lam / len(nrep), bad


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
            out = g_func(feats[:, 0], feats[:, 1],
                         np.asarray(params, dtype=np.float64))
            sub = np.column_stack([np.asarray(v, dtype=np.float64)
                                   * np.ones(len(feats)) for v in out])
        except Exception:
            return np.inf
        ok = np.all(np.isfinite(sub), axis=1)
        tol = max(1e-6, 1e-3 * abs(float(info.get('sdp_floor', 0.0))))
        shift = np.eye(norb * norb) * tol
        mats = _dmat(_rdm2_batch(n_data, sub[ok], pair_ids[ok], ls[ok],
                                 geo[ok], norb), norb) + shift
        failed = []
        for i, m in enumerate(mats):
            try:
                np.linalg.cholesky(m)
            except np.linalg.LinAlgError:
                failed.append(i)
        if failed:
            w = np.linalg.eigvalsh(mats[failed]).min(axis=1)
            acc = float(np.maximum(-w, 0.0).sum())
        else:
            acc = 0.0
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


def _row_weights(targets, masks, eps):
    w = np.ones_like(targets)
    if eps is None:
        return w
    for m in masks:
        t = np.abs(targets[m])
        w[m] = t + eps * t.mean(axis=0)
    return w


def _total_error(pred, targets, scales, masks, rw=None):
    num, den = 0.0, 0.0
    for m, s in zip(masks, scales):
        w = 1.0 / np.asarray(s, dtype=np.float64)
        r = np.ones_like(targets[m]) if rw is None else rw[m]
        num += float(np.sum(r * np.abs(pred[m] - targets[m]) * w))
        den += float(np.sum(r * w))
    return num / den if den > 0.0 else np.inf


def _violation(pred, a, b, masks):
    return float(np.mean([_bound_residual(pred[m], a[m], b[m]) for m in masks]))


def _energy(pred, data):
    jkl = np.asarray(data['jkl_int'], dtype=np.float64)
    geo = np.asarray(data['geo'], dtype=np.int64)
    sgn = np.asarray(data['sign'], dtype=np.float64)
    e0 = np.asarray(data['e_base'], dtype=np.float64)
    w = 2.0 * (pred[:, 0] * jkl[:, 0] + pred[:, 1] * jkl[:, 1]
               + pred[:, 2] * sgn * jkl[:, 2])
    return e0 + np.bincount(geo, weights=w, minlength=len(e0))


def _energy_error(pred, data, scale):
    if scale <= 0.0:
        return 0.0
    e = _energy(pred, data)
    return float(np.mean(np.abs(e - np.asarray(data['e_fci'])))) / scale


def _used_params(g_func, params, a, b, pred):
    used = []
    for i in range(len(params)):
        q = np.array(params, dtype=np.float64)
        q[i] += 1.0
        try:
            used.append(not np.allclose(_predict(g_func, q, a, b), pred))
        except Exception:
            used.append(True)
    return used


@cordel.run
def evaluate(g_func, data: dict) -> tuple:
    from scipy.optimize import minimize

    params_init = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    penalty_w = 10.0
    trace_w = 0.3
    lam_w = 0.3
    energy_w = float(data.get('energy_w', 0.0))
    psd_w = 100.0
    snap_slack = 0.01
    score_cap = 100.0
    method = str(data.get('optimizer', 'Powell'))
    full_d = bool(data.get('full_d', False))
    soft_d = bool(data.get('soft_d', False))
    psd_polish_on = bool(data.get('psd_polish', False))
    mag_eps = data.get('mag_eps')
    energy_gate = bool(data.get('energy_gate', False))
    d_tol = data.get('d_tol')
    xkey, fkey = (('xatol', 'fatol') if method == 'Nelder-Mead'
                  else ('xtol', 'ftol'))
    psd_polish = {'maxiter': 200, xkey: 1e-6, fkey: 1e-6}
    n_restarts = 16
    opt_opts = {'maxiter': 4000, xkey: 1e-8, fkey: 1e-8}

    if bool(data.get('residual', False)):
        _base = g_func

        def g_func(a, b, params):
            out = _base(a, b, params)
            if not isinstance(out, (tuple, list)) or len(out) != 3:
                raise ValueError('expected a tuple of three arrays')
            ab = np.maximum(a * b, 0.0)
            return (-2.0 * ab + out[0], ab + out[1], np.sqrt(ab) + out[2])

    feats = np.asarray(data['features'], dtype=np.float64)
    targets = np.asarray(data['targets'], dtype=np.float64)
    scales = np.asarray(data['scales'], dtype=np.float64)
    system = np.asarray(data['system'])
    masks = [system == s for s in range(len(scales))]
    rw = _row_weights(targets, masks, mag_eps)
    nrep = data.get('nrep')
    a, b = feats[:, 0], feats[:, 1]

    e_scale = (float(np.mean(np.abs(np.asarray(data['e_base'])
                                    - np.asarray(data['e_fci']))))
               if 'jkl_int' in data else 0.0)

    if e_scale > 0.0:
        _ab0 = np.maximum(a * b, 0.0)
        e_base_ref = _energy_error(
            np.column_stack([-2.0 * _ab0, _ab0, np.sqrt(_ab0)]), data, e_scale)
    else:
        e_base_ref = np.inf
    e_ref = e_base_ref if energy_gate else np.inf

    rng = np.random.default_rng(0)

    def loss(p):
        p = np.clip(p, -1e4, 1e4)
        try:
            pred = _predict(g_func, p, a, b)
        except ValueError:
            return 1e10
        err = _total_error(pred, targets, scales, masks, rw)
        val = (err + penalty_w * _violation(pred, a, b, masks)
               + energy_w * _energy_error(pred, data, e_scale))
        if full_d and nrep:
            val += psd_w * _lam_residual(g_func, p, nrep)
        return val

    best = None
    for k in range(n_restarts):
        p_init = params_init if k == 0 else rng.normal(0.0, 0.5, size=len(params_init))
        opt = minimize(loss, p_init, method=method, options=opt_opts)
        if best is None or opt.fun < best.fun:
            best = opt
    polish = minimize(loss, best.x, method=method, options=opt_opts)
    if polish.fun < best.fun:
        best = polish
    if nrep and psd_polish_on:
        obj = (loss if full_d else
               (lambda p: loss(p) + psd_w * _lam_residual(g_func, p, nrep)))
        best = minimize(obj, best.x, method=method, options=psd_polish)
    params_opt = np.clip(best.x, -1e4, 1e4)
    snapped = _snap(params_opt)
    if not np.array_equal(snapped, params_opt):
        base = loss(params_opt)
        if loss(snapped) <= base + snap_slack * abs(base):
            params_opt = snapped

    pred = _predict(g_func, params_opt, a, b)
    per_block = _errors(pred, targets, scales, masks)
    err = _total_error(pred, targets, scales, masks, rw)
    viol = _violation(pred, a, b, masks)
    tr_err, lam, bad = (_nrep(g_func, params_opt, nrep, d_tol)
                        if nrep else (0.0, 0.0, False))
    e_err = _energy_error(pred, data, e_scale)
    score = -(err + penalty_w * viol + trace_w * tr_err + lam_w * lam
              + energy_w * e_err)
    over_energy = e_err > e_ref
    if bad and not soft_d:
        score = -np.inf
    if over_energy:
        score = -np.inf
    over_cap = np.isfinite(score) and score < -score_cap
    if over_cap:
        score = -np.inf
    used = _used_params(g_func, params_opt, a, b, pred)

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    lists = ['[' + ', '.join(f'{v:.4f}' for v in row) + ']' for row in per_block]
    if len(lists) == 1:
        blocks = f'output errors={lists[0]}'
    else:
        blocks = 'output errors per dataset: ' + '  '.join(
            f'{i + 1} {row}' for i, row in enumerate(lists))
    print(f'  [result] rel_err={err:.6f}  {blocks}  '
          f'bound_viol={viol:.4e}  trace_err={tr_err:.3e}  neg_eig={lam:.3e}  '
          f'energy={e_err:.4g} (baseline {e_base_ref:.4g})  '
          f'score={score:.6f}  p*=[{p_str}]  iters={best.nit}')
    fitted = ', '.join(f'{v:.4g}' if u else 'unused' for v, u in zip(params_opt, used))
    note = ('  WARNING: D not positive semidefinite' if bad and soft_d
            else '  REJECTED: D not positive semidefinite' if bad else '')
    if over_energy:
        note += ('  REJECTED: energy error %.4g above the PNOF5 baseline %.4g'
                 % (e_err, e_ref))
    if over_cap:
        note += '  REJECTED: loss above the %g cap' % score_cap
    feedback = (f'score={score:.4g}  {blocks}  '
                f'energy error={e_err:.4g} (reference functional {e_base_ref:.4g}, '
                f'{"BELOW" if e_err < e_base_ref * 0.999 else "matching" if e_err < e_base_ref * 1.001 else "above"} it)  '
                f'inequality penalty={viol:.2g}  trace error={tr_err:.2g}  '
                f'negative eigenvalue={lam:.2g}{note}  '
                f'fitted params=[{fitted}]')
    return score, {'params_opt': params_opt.tolist(), 'rel_err': err,
                   'per_block': per_block.tolist(), 'bound_viol': viol,
                   'trace_err': tr_err, 'neg_eig': lam,
                   'feedback': feedback}


@cordel.evolve
def g(a: np.ndarray, b: np.ndarray, params: np.ndarray) -> tuple:
    return (params[0] * a, params[1] * b, params[2] * (a + b))
