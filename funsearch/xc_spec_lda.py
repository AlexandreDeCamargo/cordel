"""Symbolic regression for a scalar field transform via FunSearch.

Target: recover a reference mapping  f(values) -> output  on precomputed
grids of non-negative scalar field data.

Each candidate  transform(values, params) -> array  is scored by how well
it reproduces the reference output across all grid points and samples.
The optimizer fits params automatically — the LLM only needs to propose
the functional form.

Variable names are intentionally generic so the LLM must discover the
relationship from data alone.

MAX_NPARAMS = 2:  params[0] is a scale factor, params[1] is an exponent.
"""
import numpy as np
from scipy.optimize import minimize

MAX_NPARAMS = 2
PARAMS_INIT = [0.1, 0.1]


@funsearch.run
def evaluate(transform_func, data: dict) -> tuple:
    """Score a candidate transform against reference grid data.

    Args:
        transform_func: Candidate function  transform(values, params) -> np.ndarray.
        data:  Pre-computed reference dict with keys:
                 rho_ref, w_ref, exc_ref
    """
    field_grids   = data['rho_ref']
    weights       = data['w_ref']
    target_curves = data['exc_ref']

    p0 = np.array(PARAMS_INIT, dtype=float)

    # ------------------------------------------------------------------ #
    # Fit params by minimising weighted squared error on grids             #
    # ------------------------------------------------------------------ #
    def loss(p):
        p = np.clip(p, -20.0, 20.0)
        total = 0.0
        for vals, w, target in zip(field_grids, weights, target_curves):
            try:
                pred = np.asarray(transform_func(vals, p), dtype=float)
                if not np.all(np.isfinite(pred)):
                    return 1e10
                diff = pred - target
                total += float(np.dot(diff * diff, w))
            except Exception:
                return 1e10
        return total / max(len(field_grids), 1)

    opt = minimize(
        loss, p0, method='Nelder-Mead',
        options={'maxiter': 2000, 'xatol': 1e-6, 'fatol': 1e-8},
    )
    params_opt = np.clip(opt.x, -20.0, 20.0)

    # ------------------------------------------------------------------ #
    # Final score: negative normalised RMSE across all grids               #
    # ------------------------------------------------------------------ #
    errors = []
    for vals, w, target in zip(field_grids, weights, target_curves):
        try:
            pred = np.asarray(transform_func(vals, params_opt), dtype=float)
            if not np.all(np.isfinite(pred)):
                return -float('inf'), {}
            diff = pred - target
            rmse = float(np.sqrt(np.dot(diff * diff, w)
                                  / (np.sum(w) + 1e-30)))
            errors.append(rmse)
        except Exception:
            return -float('inf'), {}

    if not errors:
        return -float('inf'), {}

    mean_rmse = float(np.mean(errors))
    scale     = float(np.mean([np.max(np.abs(t)) for t in target_curves])) + 1e-10
    score     = -mean_rmse / scale

    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
    print(f'  [result] mean_rmse={mean_rmse:.6f}  '
          f'score={score:.6f}  p*=[{p_str}]  iters={opt.nit}')
    return score, {'params_opt': params_opt.tolist()}


@funsearch.evolve
def transform(values: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Compute an output field from input magnitudes and free parameters.

    Args:
        values: 1-D array of non-negative magnitudes at grid points.
        params: Free coefficients, optimised automatically each round.

    Returns:
        1-D array of the same shape as rho. 
    """
    return values
