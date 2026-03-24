# FunSearch best functions
# Updated: 2026-03-23 22:13:27  |  evaluations: 1  |  best score: -1.759072

import numpy as np


# Rank 1  |  score: -1.759072  |  iteration: 1
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-0.738, 0.333, 0, 0])) -> np.ndarray:
    """Candidate XC energy density per electron as a function of local density.

    Args:
        rho:    1-D array of non-negative electron density values at grid points.
        params: Free coefficients (max 4), optimised automatically each round.
                  params[0], params[1] — first term:  scale * rho^exponent
                  params[2], params[3] — second term: scale * rho^exponent

    Returns:
        1-D array of same shape as rho (XC energy density, typically negative).

    The default values shown here are the best found so far — build on them.
    """
    return params[0] * rho ** params[1]


