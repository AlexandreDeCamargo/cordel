# FunSearch best functions
# Updated: 2026-03-24 16:00:55  |  evaluations: 497  |  best score: -1.262505

import numpy as np


# Rank 1  |  score: -1.262505  |  iteration: 372
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-0.84611106, -0.082188527, 0.0025404922, 0.0011037305])) -> np.ndarray:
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
    return params[0] * rho ** params[1] + params[2] * (rho ** 3) + params[3] * (rho ** 4) + 0.5 * (rho ** 5) + 0.25 * (rho ** 6) + np.exp(-rho)


# Rank 2  |  score: -1.262505  |  iteration: 378
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-0.84611106, -0.082188527, 0.0025404922, 0.0011037305])) -> np.ndarray:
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
    return params[0] * rho ** params[1] + params[2] * (rho ** 3) + params[3] * (rho ** 4) + 0.5 * (rho ** 5) + 0.25 * (rho ** 6) + np.exp(-rho)


# Rank 3  |  score: -1.262505  |  iteration: 379
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-0.84611106, -0.082188527, 0.0025404922, 0.0011037305])) -> np.ndarray:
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
    return params[0] * rho ** params[1] + params[2] * (rho ** 3) + params[3] * (rho ** 4) + 0.5 * (rho ** 5) + 0.25 * (rho ** 6) + np.exp(-rho)


# Rank 4  |  score: -1.262505  |  iteration: 380
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-0.84611106, -0.082188527, 0.0025404922, 0.0011037305])) -> np.ndarray:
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
    return params[0] * rho ** params[1] + params[2] * (rho ** 3) + params[3] * (rho ** 4) + 0.5 * (rho ** 5) + 0.25 * (rho ** 6) + np.exp(-rho)


# Rank 5  |  score: -1.262505  |  iteration: 381
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-0.84611106, -0.082188527, 0.0025404922, 0.0011037305])) -> np.ndarray:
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
    return params[0] * rho ** params[1] + params[2] * (rho ** 3) + params[3] * (rho ** 4) + 0.5 * (rho ** 5) + 0.25 * (rho ** 6) + np.exp(-rho)


# Rank 6  |  score: -1.262505  |  iteration: 392
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-0.84611106, -0.082188527, 0.0025404922, 0.0011037305])) -> np.ndarray:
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
    return params[0] * rho ** params[1] + params[2] * (rho ** 3) + params[3] * (rho ** 4) + 0.5 * (rho ** 5) + 0.25 * (rho ** 6) + np.exp(-rho)


# Rank 7  |  score: -1.262505  |  iteration: 393
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-0.84611106, -0.082188527, 0.0025404922, 0.0011037305])) -> np.ndarray:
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
    return params[0] * rho ** params[1] + params[2] * (rho ** 3) + params[3] * (rho ** 4) + 0.5 * (rho ** 5) + 0.25 * (rho ** 6) + np.exp(-rho)


# Rank 8  |  score: -1.262505  |  iteration: 395
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-0.84611106, -0.082188527, 0.0025404922, 0.0011037305])) -> np.ndarray:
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
    return params[0] * rho ** params[1] + params[2] * (rho ** 3) + params[3] * (rho ** 4) + 0.5 * (rho ** 5) + 0.25 * (rho ** 6) + np.exp(-rho)


# Rank 9  |  score: -1.262505  |  iteration: 396
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-0.84611106, -0.082188527, 0.0025404922, 0.0011037305])) -> np.ndarray:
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
    return params[0] * rho ** params[1] + params[2] * (rho ** 3) + params[3] * (rho ** 4) + 0.5 * (rho ** 5) + 0.25 * (rho ** 6) + np.exp(-rho)


# Rank 10  |  score: -1.262505  |  iteration: 398
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-0.84611106, -0.082188527, 0.0025404922, 0.0011037305])) -> np.ndarray:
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
    return params[0] * rho ** params[1] + params[2] * (rho ** 3) + params[3] * (rho ** 4) + 0.5 * (rho ** 5) + 0.25 * (rho ** 6) + np.exp(-rho)


