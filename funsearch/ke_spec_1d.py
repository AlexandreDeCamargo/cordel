import numpy as np
from scipy.optimize import minimize

MAX_NPARAMS = 5
PARAMS_INIT = [1.0, 0.0, 0.0, 0.0, 0.0]
SCALE_PENALTY_W = 10.0
SCALE_LAMBDAS = (0.5, 0.7, 1.3, 2.0)
N_RESTARTS = 8


class CandidateFailed(Exception):
    pass


def _predict_energies(ke_func, params, densities, grads, laps, dx):
    params = np.asarray(params, dtype=np.float64)
    energies = []
    for n, dn, d2n in zip(densities, grads, laps):
        t_local = np.asarray(ke_func(n, dn, d2n, params), dtype=np.float64)
        if t_local.shape != n.shape or not np.all(np.isfinite(t_local)):
            raise CandidateFailed('non-finite or mis-shaped integrand')
        energies.append(float(np.sum(t_local[:-1] + t_local[1:]) * 0.5 * dx))
    return np.asarray(energies, dtype=np.float64)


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


@funsearch.run
def evaluate(ke_func, data: dict) -> tuple:
    densities = data['densities']
    grads = data['grads']
    laps = data['laps']
    t_ref = np.asarray(data['T_ref'], dtype=np.float64)
    dx = float(data['dx'])
    a_probe = np.asarray(densities[0], dtype=np.float64)
    b_probe = np.asarray(grads[0], dtype=np.float64)
    c_probe = np.asarray(laps[0], dtype=np.float64)

    rng = np.random.default_rng(0)

    def loss(p):
        p = np.clip(p, -1e4, 1e4)
        try:
            t_pred = _predict_energies(ke_func, p, densities, grads, laps, dx)
        except CandidateFailed:
            return 1e10
        mae = float(np.mean(np.abs(t_pred - t_ref)))
        pen = _scale_residual(ke_func, p, a_probe, b_probe, c_probe)
        return mae + SCALE_PENALTY_W * pen

    best = None
    for k in range(N_RESTARTS):
        p_init = (np.array(PARAMS_INIT, dtype=np.float64) if k == 0
                  else rng.normal(0.0, 0.5, size=len(PARAMS_INIT)))
        opt = minimize(
            loss, p_init, method='Nelder-Mead',
            options={'maxiter': 400, 'xatol': 1e-4, 'fatol': 1e-4},
        )
        if best is None or opt.fun < best.fun:
            best = opt
    params_opt = np.clip(best.x, -1e4, 1e4)

    t_pred = _predict_energies(ke_func, params_opt, densities, grads, laps, dx)
    mae = float(np.mean(np.abs(t_pred - t_ref)))
    pen = _scale_residual(ke_func, params_opt, a_probe, b_probe, c_probe)
    score = -(mae + SCALE_PENALTY_W * pen)

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    print(f'  [result] MAE={mae:.6f} Ha  scale_viol={pen:.4f}  '
          f'score={score:.6f}  p*=[{p_str}]  iters={best.nit}')
    return score, {'params_opt': params_opt.tolist(), 'mae': mae, 'scale_viol': pen}


@funsearch.evolve
def f(a: np.ndarray, b: np.ndarray, c: np.ndarray,
      params: np.ndarray) -> np.ndarray:
    return params[0] * a ** 3
