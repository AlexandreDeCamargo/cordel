import numpy as np
from scipy.optimize import minimize

MAX_NPARAMS = 5
PARAMS_INIT = [1.0, 0.0, 0.0, 0.0, 0.0]
SCALE_PENALTY_W = 10.0
NEG_PENALTY_W = 1.0
SCALE_LAMBDAS = (0.5, 0.7, 1.3, 2.0)
N_RESTARTS = 8
SNAP_TOL = 5e-3
SNAP_MAX_DENOM = 8
SNAP_SLACK = 0.01


class CandidateFailed(Exception):
    pass


def _snap(params, tol=SNAP_TOL, max_denom=SNAP_MAX_DENOM):
    out = []
    for v in params:
        v = float(v)
        hit = v
        for d in range(1, max_denom + 1):
            cand = round(v * d) / d
            if abs(cand - v) <= tol:
                hit = cand
                break
        out.append(hit)
    return np.asarray(out, dtype=np.float64)


def _predict_energies(ke_func, params, densities, grads, laps, dx):
    params = np.asarray(params, dtype=np.float64)
    energies, negative = [], []
    for n, dn, d2n in zip(densities, grads, laps):
        t_local = np.asarray(ke_func(n, dn, d2n, params), dtype=np.float64)
        if t_local.shape != n.shape or not np.all(np.isfinite(t_local)):
            raise CandidateFailed('non-finite or mis-shaped integrand')
        energies.append(float(np.sum(t_local[:-1] + t_local[1:]) * 0.5 * dx))
        neg = np.maximum(-t_local, 0.0)
        negative.append(float(np.sum(neg[:-1] + neg[1:]) * 0.5 * dx))
    return (np.asarray(energies, dtype=np.float64),
            float(np.mean(negative)))


def _scale_residual(ke_func, params, a, b, c):
    t0 = np.asarray(ke_func(a, b, c, params), dtype=np.float64)
    if not np.all(np.isfinite(t0)):
        return 1e3
    out = []
    for lam in SCALE_LAMBDAS:
        tl = np.asarray(ke_func(lam * a, lam ** 2 * b, lam ** 3 * c, params), dtype=np.float64)
        if not np.all(np.isfinite(tl)):
            return 1e3
        ref = lam ** 3 * t0
        out.append(float(np.mean(np.abs(tl - ref) / (np.abs(ref) + 1.0))))
    return float(np.mean(out))


def _used_params(func, params, n, dn, d2n):
    base = np.asarray(func(n, dn, d2n, np.asarray(params, dtype=np.float64)),
                      dtype=np.float64) * np.ones_like(n)
    used = []
    for i in range(len(params)):
        q = np.array(params, dtype=np.float64)
        q[i] += 1.0
        try:
            trial = np.asarray(func(n, dn, d2n, q), dtype=np.float64) * np.ones_like(n)
            used.append(not np.allclose(trial, base))
        except Exception:
            used.append(True)
    return used


@cordel.run
def evaluate(ke_func, data: dict) -> tuple:
    densities = data['densities']
    grads = data['grads']
    laps = data['laps']
    t_ref = np.asarray(data['T_ref'], dtype=np.float64)
    dx = float(data['dx'])
    a_probe = np.asarray(densities[0], dtype=np.float64)
    b_probe = np.asarray(grads[0], dtype=np.float64)
    c_probe = np.asarray(laps[0], dtype=np.float64)

    scale_w = float(data.get('scale_penalty_w', SCALE_PENALTY_W))
    neg_w = float(data.get('neg_penalty_w', NEG_PENALTY_W))

    rng = np.random.default_rng(0)

    def loss(p):
        p = np.clip(p, -1e4, 1e4)
        try:
            t_pred, neg = _predict_energies(ke_func, p, densities, grads, laps, dx)
        except CandidateFailed:
            return 1e10
        mae = float(np.mean(np.abs(t_pred - t_ref)))
        pen = _scale_residual(ke_func, p, a_probe, b_probe, c_probe)
        return mae + scale_w * pen + neg_w * neg

    best = None
    for k in range(N_RESTARTS):
        p_init = (np.array(PARAMS_INIT, dtype=np.float64) if k == 0
                  else rng.normal(0.0, 0.5, size=len(PARAMS_INIT)))
        opt = minimize(
            loss, p_init, method='Powell',
            options={'maxiter': 4000, 'xtol': 1e-8, 'ftol': 1e-8},
        )
        if best is None or opt.fun < best.fun:
            best = opt
    params_opt = np.clip(best.x, -1e4, 1e4)
    snapped = _snap(params_opt)
    if not np.array_equal(snapped, params_opt):
        base = loss(params_opt)
        if loss(snapped) <= base + SNAP_SLACK * abs(base):
            params_opt = snapped

    t_pred, neg = _predict_energies(ke_func, params_opt, densities, grads, laps, dx)
    test = data.get('test')
    if test:
        t_test, _ = _predict_energies(ke_func, params_opt, test['densities'],
                                     test['grads'], test['laps'], dx)
        r_test = np.asarray(test['T_ref'], dtype=np.float64)
        mae_test = float(np.mean(np.abs(t_test - r_test)))
        rel_test = float(np.mean(np.abs(t_test - r_test)
                                 / np.abs(r_test))) * 100.0
    else:
        mae_test = rel_test = float('nan')
    mae = float(np.mean(np.abs(t_pred - t_ref)))
    rel = float(np.mean(np.abs(t_pred - t_ref) / np.abs(t_ref))) * 100.0
    pen = _scale_residual(ke_func, params_opt, a_probe, b_probe, c_probe)
    score = -(mae + scale_w * pen + neg_w * neg)

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    print(f'  [result] MAE={mae:.6f} Ha  rel={rel:.5f}%  scale_viol={pen:.4f}  '
          f'neg_part={neg:.4f} Ha  test_rel={rel_test:.5f}%  score={score:.6f}  p*=[{p_str}]  iters={best.nit}')
    used = _used_params(ke_func, params_opt, densities[0], grads[0], laps[0])
    fitted = ', '.join(f'{v:.4g}' if u else 'unused'
                       for v, u in zip(params_opt, used))
    feedback = (f'score={score:.4g}  relative error={rel:.4g}%  '
                f'held-out error={rel_test:.4g}%  '
                f'scaling violation={pen:.2g}  negative part={neg:.2g}  '
                f'fitted params=[{fitted}]')
    return score, {'params_opt': params_opt.tolist(), 'mae': mae, 'scale_viol': pen,
                   'neg_part': neg, 'rel_pct': rel,
                   'mae_test': mae_test, 'rel_pct_test': rel_test,
                   'feedback': feedback}


@cordel.evolve
def f(a: np.ndarray, b: np.ndarray, c: np.ndarray,
      params: np.ndarray) -> np.ndarray:
    return params[0] * a
