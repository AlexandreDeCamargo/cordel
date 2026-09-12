import numpy as np


def _predict(g_func, params, cols, live):
    out = g_func(*cols, np.asarray(params, dtype=np.float64))
    v = np.asarray(out, dtype=np.float64) * np.ones_like(cols[0])
    if v.shape != cols[0].shape or not np.all(np.isfinite(v[live])):
        raise ValueError('non-finite or mis-shaped output')
    return np.where(np.isfinite(v), v, 0.0)


def _errors(pred, targets, scales, masks):
    return np.array([np.mean(np.abs(pred[m] - targets[m])) / s
                     for m, s in zip(masks, scales)])


def _total_errors(pred, data, geo_masks, e_scales):
    weight = 4.0 * np.asarray(data['integral'], dtype=np.float64)
    e_pred = data['e_base'] + np.bincount(data['geo'], weights=pred * weight,
                                          minlength=len(data['e_base']))
    return np.array([np.mean(np.abs(e_pred[m] - data['e_fci'][m])) / s
                     for m, s in zip(geo_masks, e_scales)])


def _used_params(g_func, params, cols, live, pred):
    used = []
    for i in range(len(params)):
        q = np.array(params, dtype=np.float64)
        q[i] += 1.0
        try:
            used.append(not np.allclose(_predict(g_func, q, cols, live), pred))
        except Exception:
            used.append(True)
    return used


@funsearch.run
def evaluate(g_func, data: dict) -> tuple:
    from scipy.optimize import minimize

    params_init = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    n_restarts = 16
    powell = {'maxiter': 4000, 'xtol': 1e-8, 'ftol': 1e-8}

    feats = np.asarray(data['features'], dtype=np.float64)
    targets = np.asarray(data['targets'], dtype=np.float64)
    scales = np.asarray(data['scales'], dtype=np.float64)
    system = np.asarray(data['system'])
    live = np.asarray(data['live'], dtype=bool)
    cols = [feats[:, k] for k in range(feats.shape[1])]
    row_masks = [(system == k) & live for k in range(len(scales))]
    geo_masks = [np.asarray(data['geo_system']) == k for k in range(len(scales))]
    e_scales = [np.mean(np.abs(data['e_base'][m] - data['e_fci'][m])) for m in geo_masks]

    rng = np.random.default_rng(0)

    def loss(p):
        p = np.clip(p, -1e4, 1e4)
        try:
            pred = _predict(g_func, p, cols, live)
        except ValueError:
            return 1e10
        err = float(np.mean(_errors(pred, targets, scales, row_masks)))
        total = float(np.mean(_total_errors(pred, data, geo_masks, e_scales)))
        return err + total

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

    pred = _predict(g_func, params_opt, cols, live)
    per_row = _errors(pred, targets, scales, row_masks)
    totals = _total_errors(pred, data, geo_masks, e_scales)
    err = float(np.mean(per_row))
    score = -(err + float(np.mean(totals)))
    used = _used_params(g_func, params_opt, cols, live, pred)

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    if len(per_row) == 1:
        parts = f'output error={per_row[0]:.4f}  total error={totals[0]:.4f}'
    else:
        parts = 'per dataset, output error and total error: ' + '  '.join(
            f'{i + 1} {e:.4f} {t:.4f}' for i, (e, t) in enumerate(zip(per_row, totals)))
    print(f'  [result] {parts}  score={score:.6f}  p*=[{p_str}]  iters={best.nit}')
    fitted = ', '.join(f'{v:.4g}' if x else 'unused' for v, x in zip(params_opt, used))
    feedback = f'score={score:.4g}  {parts}  fitted params=[{fitted}]'
    return score, {'params_opt': params_opt.tolist(), 'rel_err': err,
                   'per_block': per_row.tolist(), 'total_error': totals.tolist(),
                   'feedback': feedback}


@funsearch.evolve
def g(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray,
      u: np.ndarray, v: np.ndarray, w: np.ndarray, params: np.ndarray) -> np.ndarray:
    return params[0] * a + params[1] * b
