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


@funsearch.run
def evaluate(g_func, data: dict) -> tuple:
    from scipy.optimize import minimize

    params_init = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    penalty_w = 10.0
    n_restarts = 16
    powell = {'maxiter': 4000, 'xtol': 1e-8, 'ftol': 1e-8}

    feats = np.asarray(data['features'], dtype=np.float64)
    targets = np.asarray(data['targets'], dtype=np.float64)
    scales = np.asarray(data['scales'], dtype=np.float64)
    system = np.asarray(data['system'])
    a, b, c, s = feats[:, 0], feats[:, 1], feats[:, 2], feats[:, 3]
    live = np.asarray(data['live'], dtype=bool)
    row_masks = [(system == k) & live for k in range(len(scales))]
    same_masks = [m & (s > 0.5) for m in row_masks]
    geo_masks = [np.asarray(data['geo_system']) == k for k in range(len(scales))]
    e_scales = [np.mean(np.abs(data['e_base'][m] - data['e_fci'][m])) for m in geo_masks]

    rng = np.random.default_rng(0)

    def loss(p):
        p = np.clip(p, -1e4, 1e4)
        try:
            pred = _predict(g_func, p, a, b, c, s, live)
        except ValueError:
            return 1e10
        err = float(np.mean(_errors(pred, targets, scales, same_masks)))
        total = float(np.mean(_total_errors(pred, data, geo_masks, e_scales)))
        return err + total + penalty_w * _violation(pred, a, b, row_masks)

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

    pred = _predict(g_func, params_opt, a, b, c, s, live)
    per_block = _errors(pred, targets, scales, same_masks)
    totals = _total_errors(pred, data, geo_masks, e_scales)
    err = float(np.mean(per_block))
    viol = _violation(pred, a, b, row_masks)
    score = -(err + float(np.mean(totals)) + penalty_w * viol)
    used = _used_params(g_func, params_opt, a, b, c, s, live, pred)

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    lists = ['[' + ', '.join(f'{v:.4f}' for v in row) + ']' for row in per_block]
    if len(lists) == 1:
        blocks = f'output errors (s = 1 rows)={lists[0]}  total error={totals[0]:.4f}'
    else:
        blocks = 'per dataset, output errors (s = 1 rows) and total error: ' + '  '.join(
            f'{i + 1} {row} {t:.4f}' for i, (row, t) in enumerate(zip(lists, totals)))
    print(f'  [result] rel_err={err:.6f}  {blocks}  '
          f'bound_viol={viol:.4e}  score={score:.6f}  p*=[{p_str}]  iters={best.nit}')
    fitted = ', '.join(f'{v:.4g}' if u else 'unused' for v, u in zip(params_opt, used))
    feedback = (f'score={score:.4g}  {blocks}  '
                f'inequality penalty={viol:.2g}  fitted params=[{fitted}]')
    return score, {'params_opt': params_opt.tolist(), 'rel_err': err,
                   'per_block': per_block.tolist(), 'total_error': totals.tolist(),
                   'bound_viol': viol, 'feedback': feedback}


@funsearch.evolve
def g(a: np.ndarray, b: np.ndarray, c: np.ndarray, s: np.ndarray, params: np.ndarray) -> tuple:
    return (params[0] * a, params[1] * b, params[2] * (a + b))
