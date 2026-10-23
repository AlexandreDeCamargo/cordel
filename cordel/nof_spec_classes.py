import numpy as np


def _predict(g_func, params, cols):
    with np.errstate(all='ignore'):
        out = g_func(*cols, np.asarray(params, dtype=np.float64))
    v = np.asarray(out, dtype=np.float64) * np.ones_like(cols[0])
    if v.shape != cols[0].shape or not np.all(np.isfinite(v)):
        raise ValueError('non-finite or mis-shaped output')
    return v


def _errors(pred, targets, masks, scales):
    return np.array([np.mean(np.abs(pred[m] - targets[m])) / s if s > 0 and m.any()
                     else 0.0 for m, s in zip(masks, scales)])


def _total_error(pred, data, e_scale):
    e_pred = data['e_base'] + np.bincount(data['geo'], weights=pred * data['weight'],
                                          minlength=len(data['e_base']))
    return float(np.mean(np.abs(e_pred - data['e_fci'])) / e_scale)


def _used_params(g_func, params, cols, pred):
    used = []
    for i in range(len(params)):
        q = np.array(params, dtype=np.float64)
        q[i] += 1.0
        try:
            used.append(not np.allclose(_predict(g_func, q, cols), pred))
        except Exception:
            used.append(True)
    return used


@cordel.run
def evaluate(g_func, data: dict) -> tuple:
    from scipy.optimize import minimize

    params_init = np.zeros(5)
    params_init[0] = 1.0
    n_restarts = 16
    energy_w = float(data.get('energy_w', 1.0))
    powell = {'maxiter': 4000, 'xtol': 1e-8, 'ftol': 1e-8}

    feats = np.asarray(data['features'], dtype=np.float64)
    targets = np.asarray(data['targets'], dtype=np.float64)
    fam = np.asarray(data['family'])
    scales = np.asarray(data['scales'], dtype=np.float64)
    e_scale = float(data['e_scale'])
    masks = [fam == k for k in range(3)]
    cols = [feats[:, k] for k in range(feats.shape[1])]
    rng = np.random.default_rng(0)

    def loss(p):
        p = np.clip(p, -1e4, 1e4)
        try:
            pred = _predict(g_func, p, cols)
        except ValueError:
            return 1e10
        return (float(np.mean(_errors(pred, targets, masks, scales)))
                + energy_w * _total_error(pred, data, e_scale))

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

    pred = _predict(g_func, params_opt, cols)
    per_block = _errors(pred, targets, masks, scales)
    total = _total_error(pred, data, e_scale)
    err = float(np.mean(per_block))
    score = -(err + energy_w * total)
    used = _used_params(g_func, params_opt, cols, pred)

    blocks = ('channel errors three/four/pppq=['
              + ', '.join(f'{v:.4f}' for v in per_block) + ']')
    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    print(f'  [result] rel_err={err:.6f}  {blocks}  energy error={total:.4f} '
          f'(baseline 1.0)  score={score:.6f}  p*=[{p_str}]  iters={best.nit}')
    fitted = ', '.join(f'{v:.4g}' if u else 'unused' for v, u in zip(params_opt, used))
    feedback = (f'score={score:.4g}  {blocks}  energy error={total:.4g} '
                f'(returning zeros gives 1.0)  fitted params=[{fitted}]')
    return score, {'params_opt': params_opt.tolist(), 'rel_err': err,
                   'per_block': per_block.tolist(), 'total_error': total,
                   'feedback': feedback}


@cordel.evolve
def g(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray,
      t3: np.ndarray, t4: np.ndarray, tP: np.ndarray,
      params: np.ndarray) -> np.ndarray:
    return params[0] * np.zeros_like(a)
