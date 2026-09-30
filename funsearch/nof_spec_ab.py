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


def _nrep(pred, masks, nrep):
    trace_err, lam = 0.0, 0.0
    for m, info in zip(masks, nrep):
        n_data = np.asarray(info['n_data'], dtype=np.float64)
        pair_ids = np.asarray(info['pair_ids'], dtype=np.int64)
        ls = np.asarray(info['ls_sign'], dtype=np.float64)
        ngeo, norb = n_data.shape
        n = n_data / 2.0
        sub = pred[m]
        base_tr = (n_data.sum(1) ** 2 - 0.5 * (n_data ** 2).sum(1)
                   + (2.0 * n * (1.0 - n)).sum(1))
        lmat = np.zeros((ngeo, norb, norb))
        i = np.arange(norb)
        lmat[:, i, i] = 0.5 * n_data ** 2 + 2.0 * n * (1.0 - n)
        tr = base_tr.copy()
        for k in range(len(pair_ids) // ngeo):
            p_, q_ = divmod(int(pair_ids[k * ngeo]), norb)
            sl = slice(k * ngeo, (k + 1) * ngeo)
            tr += 4.0 * sub[sl, 0]
            dl = 2.0 * sub[sl, 2] * ls[sl]
            lmat[:, p_, q_] += dl
            lmat[:, q_, p_] += dl
        nelec = float(np.round(n_data[0].sum()))
        trace_err += float(np.mean(np.abs(tr - nelec * (nelec - 1.0))))
        w = np.linalg.eigvalsh(0.5 * (lmat + np.transpose(lmat, (0, 2, 1))) / 2.0)
        lam += float(np.mean(np.maximum(-w.min(axis=1), 0.0)))
    return trace_err / len(masks), lam / len(masks)


def _errors(pred, targets, scales, masks):
    return np.array([np.mean(np.abs(pred[m] - targets[m]), axis=0) / s
                     for m, s in zip(masks, scales)])


def _violation(pred, a, b, masks):
    return float(np.mean([_bound_residual(pred[m], a[m], b[m]) for m in masks]))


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


@funsearch.run
def evaluate(g_func, data: dict) -> tuple:
    from scipy.optimize import minimize

    params_init = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    penalty_w = 10.0
    trace_w = 0.0
    lam_w = 10.0
    n_restarts = 16
    powell = {'maxiter': 4000, 'xtol': 1e-8, 'ftol': 1e-8}

    feats = np.asarray(data['features'], dtype=np.float64)
    targets = np.asarray(data['targets'], dtype=np.float64)
    scales = np.asarray(data['scales'], dtype=np.float64)
    system = np.asarray(data['system'])
    masks = [system == s for s in range(len(scales))]
    nrep = data.get('nrep')
    a, b = feats[:, 0], feats[:, 1]

    rng = np.random.default_rng(0)

    def loss(p):
        p = np.clip(p, -1e4, 1e4)
        try:
            pred = _predict(g_func, p, a, b)
        except ValueError:
            return 1e10
        err = float(np.mean(_errors(pred, targets, scales, masks)))
        return err + penalty_w * _violation(pred, a, b, masks)

    best = None
    for k in range(n_restarts):
        p_init = params_init if k == 0 else rng.normal(0.0, 0.5, size=len(params_init))
        opt = minimize(loss, p_init, method='Powell', options=powell)
        if best is None or opt.fun < best.fun:
            best = opt
    polish = minimize(loss, best.x, method='Powell', options=powell)
    if polish.fun < best.fun:
        best = polish
    params_opt = np.clip(best.x, -1e4, 1e4)

    pred = _predict(g_func, params_opt, a, b)
    per_block = _errors(pred, targets, scales, masks)
    err = float(np.mean(per_block))
    viol = _violation(pred, a, b, masks)
    tr_err, lam = (_nrep(pred, masks, nrep) if nrep else (0.0, 0.0))
    score = -(err + penalty_w * viol + trace_w * tr_err + lam_w * lam)
    used = _used_params(g_func, params_opt, a, b, pred)

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    lists = ['[' + ', '.join(f'{v:.4f}' for v in row) + ']' for row in per_block]
    if len(lists) == 1:
        blocks = f'output errors={lists[0]}'
    else:
        blocks = 'output errors per dataset: ' + '  '.join(
            f'{i + 1} {row}' for i, row in enumerate(lists))
    print(f'  [result] rel_err={err:.6f}  {blocks}  '
          f'bound_viol={viol:.4e}  trace_err={tr_err:.3e}  neg_eig={lam:.3e}  score={score:.6f}  p*=[{p_str}]  iters={best.nit}')
    fitted = ', '.join(f'{v:.4g}' if u else 'unused' for v, u in zip(params_opt, used))
    feedback = (f'score={score:.4g}  {blocks}  '
                f'inequality penalty={viol:.2g}  trace error={tr_err:.2g}  '
                f'negative eigenvalue={lam:.2g}  fitted params=[{fitted}]')
    return score, {'params_opt': params_opt.tolist(), 'rel_err': err,
                   'per_block': per_block.tolist(), 'bound_viol': viol,
                   'trace_err': tr_err, 'neg_eig': lam,
                   'feedback': feedback}


@funsearch.evolve
def g(a: np.ndarray, b: np.ndarray, params: np.ndarray) -> tuple:
    return (params[0] * a, params[1] * b, params[2] * (a + b))
