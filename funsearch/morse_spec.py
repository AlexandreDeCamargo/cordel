import inspect
 
import numpy as np
from scipy.optimize import minimize
 
 
@funsearch.run
def evaluate(potential_func, distances: np.ndarray, target: np.ndarray):
    """Score a candidate by fitting its params array to the target curve."""
    sig = inspect.signature(potential_func)
    p = sig.parameters.get('params')
    if (p is not None
            and p.default is not inspect.Parameter.empty
            and hasattr(p.default, '__len__')):
        x0 = np.array([float(v) for v in p.default], dtype=float)
    else:
        x0 = np.array([0.5, 1.5, 1.2])   # fallback: e, a, r_e
 
    x0 = np.clip(x0, -20.0, 20.0)
 
    def mse(params: np.ndarray) -> float:
        try:
            cand = np.array([potential_func(r, params) for r in distances])
            if not np.all(np.isfinite(cand)):
                return 1e10
            return float(np.mean((cand - target) ** 2))
        except Exception:
            return 1e10
 
    result = minimize(
        mse,
        x0=x0,
        method='Nelder-Mead',
        options={'maxiter': 5000, 'xatol': 1e-8, 'fatol': 1e-12},
    )
    p_opt = np.clip(result.x, -20.0, 20.0)  # manual clip to keep defaults sane
 
    try:
        candidate = np.array([potential_func(r, p_opt) for r in distances])
    except Exception:
        return -float('inf'), {}
    mask = np.isfinite(candidate) & np.isfinite(target)
    if not np.any(mask):
        return -float('inf'), {}
 
    rmse  = np.sqrt(np.mean((candidate[mask] - target[mask]) ** 2))
    scale = np.max(np.abs(target[mask])) + 1e-10
    score = float(-rmse / scale)
 
    params_str = '[' + ', '.join(f'{v:.6g}' for v in p_opt) + ']'
    return score, {'default_args': f'r: float, params={params_str}'}
 
 
@funsearch.evolve
def function(r: float, params=[0.5, 1.5, 1.2]) -> float:
    """
    IMPORTANT: write ONLY the body. Use params[0], params[1], params[2], ...
    as free numerical coefficients in any expression of r. Do NOT redefine params.
    """
    e   = params[0]
    a   = params[1]
    r_e = params[2]
    return e * (r - r_e) ** 2