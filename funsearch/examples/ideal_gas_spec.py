import numpy as np
from scipy.optimize import minimize

MAX_NPARAMS = 4   
_PARAMS_INIT = np.ones(MAX_NPARAMS)


@funsearch.run
def evaluate(formula_func, data: list, target: np.ndarray):
    """Score a candidate formula by fitting params to target values.

    Args:
        formula_func: Candidate function formula(x0, x1, x2, params) -> np.ndarray.
        data:   Python list of (x0, x1, x2) tuples 
        target: 1-D array of target scalar values.
    """
    arr = np.asarray(data, dtype=float)   # (N, 3)
    x0, x1, x2 = arr[:, 0], arr[:, 1], arr[:, 2]

    def loss(params: np.ndarray) -> float:
        try:
            pred = formula_func(x0, x1, x2, np.asarray(params))
            if pred is None or not np.all(np.isfinite(pred)):
                return 1e10
            return float(np.mean((pred - target) ** 2))
        except Exception:
            return 1e10

    result = minimize(loss, _PARAMS_INIT.copy(), method='Nelder-Mead',
                      options={'maxiter': 10000, 'xatol': 1e-8, 'fatol': 1e-12})
    p_opt = result.x

    try:
        pred = formula_func(x0, x1, x2, p_opt)
    except Exception:
        return -float('inf'), {}

    if pred is None:
        return -float('inf'), {}

    mask = np.isfinite(pred) & np.isfinite(target)
    if not np.any(mask):
        return -float('inf'), {}

    rmse  = np.sqrt(np.mean((pred[mask] - target[mask]) ** 2))
    scale = np.max(np.abs(target[mask])) + 1e-10
    score = float(-rmse / scale)

    return score, {}


@funsearch.evolve
def formula(x0: np.ndarray, x1: np.ndarray, x2: np.ndarray,
            params: np.ndarray) -> np.ndarray:
    """Find a formula that maps (x0, x1, x2) to the observed output.

    Args:
        x0:     Input variable array, values in approximately [1, 100].
        x1:     Input variable array, values in approximately [300, 400].
        x2:     Input variable array, values in approximately [1, 100].
        params: Array of up to 10 free numeric coefficients.
                These are optimised automatically — do NOT hardcode numbers,
                use params[0], params[1], … instead.

    Returns:
        Predicted output as a numpy array, same shape as x0.
    """
    return params[0] * x0 * x1
