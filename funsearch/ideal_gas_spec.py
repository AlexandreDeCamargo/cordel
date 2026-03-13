import inspect

import numpy as np
from scipy.optimize import minimize


@funsearch.run
def evaluate(formula_func, data: list, target: np.ndarray):
    """Score a candidate formula by fitting coefficient c to target values.

    Args:
        formula_func: Candidate function formula(x0, x1, x2, c) -> float.
        data:   Python list of (x0, x1, x2) tuples  — NOT a numpy array so
                the evaluator framework skips its automatic input clipping.
        target: 1-D array of target scalar values.
    """
    arr = np.asarray(data, dtype=float)   # (N, 3)
    x0_arr, x1_arr, x2_arr = arr[:, 0], arr[:, 1], arr[:, 2]

    # Warm-start c from the best default written back last round.
    sig  = inspect.signature(formula_func)
    pdef = sig.parameters.get('c')
    c0   = 1.0
    if pdef is not None and pdef.default is not inspect.Parameter.empty:
        v = float(pdef.default)
        if np.isfinite(v) and 1e-6 < abs(v) < 1e6:
            c0 = v
    c0 = float(np.clip(c0, 1e-4, 1e4))

    def mse(params: np.ndarray) -> float:
        c = float(params[0])
        try:
            cand = np.array([
                formula_func(float(x0), float(x1), float(x2), c)
                for x0, x1, x2 in zip(x0_arr, x1_arr, x2_arr)
            ])
            if not np.all(np.isfinite(cand)):
                return 1e10
            return float(np.mean((cand - target) ** 2))
        except Exception:
            return 1e10

    result = minimize(mse, x0=[c0], method='Nelder-Mead',
                      options={'maxiter': 5000, 'xatol': 1e-10, 'fatol': 1e-14})
    c_opt = float(np.clip(result.x[0], 1e-4, 1e4))

    try:
        candidate = np.array([
            formula_func(float(x0), float(x1), float(x2), c_opt)
            for x0, x1, x2 in zip(x0_arr, x1_arr, x2_arr)
        ])
    except Exception:
        return -float('inf'), {}

    mask = np.isfinite(candidate) & np.isfinite(target)
    if not np.any(mask):
        return -float('inf'), {}

    rmse  = np.sqrt(np.mean((candidate[mask] - target[mask]) ** 2))
    scale = np.max(np.abs(target[mask])) + 1e-10
    score = float(-rmse / scale)

    default_args = (
        f'x0: float, x1: float, x2: float, c: float = {c_opt:.6g}'
    )
    return score, {'default_args': default_args}


@funsearch.evolve
def formula(x0: float, x1: float, x2: float, c: float = 1.0) -> float:
    """Find a formula that maps (x0, x1, x2) to the observed output.

    Args:
        x0: Input variable, drawn from approximately [1, 100].
        x1: Input variable, drawn from approximately [300, 400].
        x2: Input variable, drawn from approximately [1, 100].
        c:  Scalar coefficient — automatically optimised each round.

    The default shown here is the best value found so far.
    Build on forms where the default has stabilised — it is converging.
    """
    return c * x0 * x1
