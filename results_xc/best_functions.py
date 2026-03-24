# FunSearch best functions
# Updated: 2026-03-23 16:45:37  |  evaluations: 44  |  best score: -0.022497

import numpy as np


# Rank 1  |  score: -0.022497  |  iteration: 2
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([3.4247544, 0.0096353265, -0.014900681, -0.003696449])) -> np.ndarray:
    """XC energy density per electron as a function of electron density.

    Args:
        rho:    1-D array of electron density values at grid points (>= 0).
        params: Free coefficients (max 4), optimised automatically each round.

    Returns:
        1-D array, same shape as rho.
    """
    # Compute the exchange-correlation energy density as a function of electron density.
    n = rho / 2  # Normalise to half the number of electrons (since this is an LDA functional).
    xc_energy = (params[0] * n + params[1]) * np.log(n)

    return xc_energy


# Rank 2  |  score: -0.022497  |  iteration: 31
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([3.4247544, 0.0096353265, -0.014900681, -0.003696449])) -> np.ndarray:
    """XC energy density per electron as a function of electron density.

    Args:
        rho:    1-D array of electron density values at grid points (>= 0).
        params: Free coefficients (max 4), optimised automatically each round.

    Returns:
        1-D array, same shape as rho.
    """
    n = rho / 2  # Normalise to half the number of electrons (since this is an LDA functional).
    xc_energy = (params[0] * n + params[1]) * np.log(n)

    return xc_energy


# Rank 3  |  score: -0.022497  |  iteration: 32
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([3.4247544, 0.0096353265, -0.014900681, -0.003696449])) -> np.ndarray:
    """XC energy density per electron as a function of electron density.

    Args:
        rho:    1-D array of electron density values at grid points (>= 0).
        params: Free coefficients (max 4), optimised automatically each round.

    Returns:
        1-D array, same shape as rho.
    """
    n = rho / 2  # Normalise to half the number of electrons (since this is an LDA functional).
    xc_energy = (params[0] * n + params[1]) * np.log(n)

    return xc_energy


# Rank 4  |  score: -0.022497  |  iteration: 33
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([3.4247544, 0.0096353265, -0.014900681, -0.003696449])) -> np.ndarray:
    """XC energy density per electron as a function of electron density.

    Args:
        rho:    1-D array of electron density values at grid points (>= 0).
        params: Free coefficients (max 4), optimised automatically each round.

    Returns:
        1-D array, same shape as rho.
    """
    n = rho / 2  # Normalise to half the number of electrons (since this is an LDA functional).
    xc_energy = (params[0] * n + params[1]) * np.log(n)

    return xc_energy


# Rank 5  |  score: -0.022497  |  iteration: 34
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([3.4247544, 0.0096353265, -0.014900681, -0.003696449])) -> np.ndarray:
    """XC energy density per electron as a function of electron density.

    Args:
        rho:    1-D array of electron density values at grid points (>= 0).
        params: Free coefficients (max 4), optimised automatically each round.

    Returns:
        1-D array, same shape as rho.
    """
    n = rho / 2  # Normalise to half the number of electrons (since this is an LDA functional).
    xc_energy = (params[0] * n + params[1]) * np.log(n)

    return xc_energy


# Rank 6  |  score: -0.022497  |  iteration: 43
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([3.4247544, 0.0096353265, -0.014900681, -0.003696449])) -> np.ndarray:
    """XC energy density per electron as a function of electron density.

    Args:
        rho:    1-D array of electron density values at grid points (>= 0).
        params: Free coefficients (max 4), optimised automatically each round.

    Returns:
        1-D array, same shape as rho.
    """
    n = rho / 2  # Normalise to half the number of electrons (since this is an LDA functional).
    xc_energy = (params[0] * n + params[1]) * np.log(n)

    return xc_energy


# Rank 7  |  score: -0.022497  |  iteration: 44
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([3.4247544, 0.0096353265, -0.014900681, -0.003696449])) -> np.ndarray:
    """XC energy density per electron as a function of electron density.

    Args:
        rho:    1-D array of electron density values at grid points (>= 0).
        params: Free coefficients (max 4), optimised automatically each round.

    Returns:
        1-D array, same shape as rho.
    """
    n = rho / 2  # Normalise to half the number of electrons (since this is an LDA functional).
    xc_energy = (params[0] * n + params[1]) * np.log(n)

    return xc_energy


# Rank 8  |  score: -0.042694  |  iteration: 15
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-4.810625, -0.13070991, 163.77259, 1.5440324])) -> np.ndarray:
    """XC energy density per electron as a function of electron density.

    Args:
        rho:    1-D array of electron density values at grid points (>= 0).
        params: Free coefficients (max 4), optimised automatically each round.

    Returns:
        1-D array, same shape as rho.
    """
    return params[0] * rho + params[1] + params[2] * rho ** 3 + params[3] * rho ** 4


# Rank 9  |  score: -0.042694  |  iteration: 35
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-4.810625, -0.13070991, 163.77259, 1.5440324])) -> np.ndarray:
    """XC energy density per electron as a function of electron density.

    Args:
        rho:    1-D array of electron density values at grid points (>= 0).
        params: Free coefficients (max 4), optimised automatically each round.

    Returns:
        1-D array, same shape as rho.
    """
    return params[0] * rho + params[1] + params[2] * rho ** 3 + params[3] * rho ** 4


# Rank 10  |  score: -0.042694  |  iteration: 36
def xc_energy(rho: np.ndarray, params: np.ndarray = np.array([-4.810625, -0.13070991, 163.77259, 1.5440324])) -> np.ndarray:
    """XC energy density per electron as a function of electron density.

    Args:
        rho:    1-D array of electron density values at grid points (>= 0).
        params: Free coefficients (max 4), optimised automatically each round.

    Returns:
        1-D array, same shape as rho.
    """
    return params[0] * rho + params[1] + params[2] * rho ** 3 + params[3] * rho ** 4


