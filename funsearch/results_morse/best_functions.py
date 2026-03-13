# FunSearch best functions
# Updated: 2026-03-10 19:50:03  |  evaluations: 174  |  best score: -0.301912

import numpy as np


# Rank 1  |  score: -0.301912  |  iteration: 169
def function(r: float, params=[-20, -0.687993, -20]) -> float:
    """
    IMPORTANT: write ONLY the body. Use params[0], params[1], params[2], ...
    as free numerical coefficients in any expression of r. Do NOT redefine params.
    """
    e   = params[0]
    a   = params[1]
    r_e = params[2]
    return e * (r - r_e) ** 2 - a * (r - r_e) ** 3


# Rank 2  |  score: -0.308941  |  iteration: 172
def function(r: float, params=[-20, 20, -11.502]) -> float:
    """
    IMPORTANT: write ONLY the body. Use params[0], params[1], params[2], ...
    as free numerical coefficients in any expression of r. Do NOT redefine params.
    """
    e   = params[0]
    a   = params[1]
    r_e = params[2]
    return e  * (r - r_e)**2 * (1 + np.cos(a * (r - r_e)**2))


# Rank 3  |  score: -0.351340  |  iteration: 144
def function(r: float, params=[-20, -20, 1.33824]) -> float:
    """
    IMPORTANT: write ONLY the body. Use params[0], params[1], params[2], ...
    as free numerical coefficients in any expression of r. Do NOT redefine params.
    """
    e   = params[0]
    a   = params[1]
    r_e = params[2]
    return e * (a * (r - r_e) ** 3 + r_e ** 3)


# Rank 4  |  score: -0.354064  |  iteration: 55
def function(r: float, params=[-20, -20, -1.4133]) -> float:
    """
    IMPORTANT: write ONLY the body. Use params[0], params[1], params[2], ...
    as free numerical coefficients in any expression of r. Do NOT redefine params.
    """
    e   = params[0]
    a   = params[1]
    r_e = params[2]
    return a * np.exp(-(r - r_e)**2) + e * (r - r_e)**2


# Rank 5  |  score: -0.354064  |  iteration: 103
def function(r: float, params=[-20, -20, -1.4133]) -> float:
    """
    IMPORTANT: write ONLY the body. Use params[0], params[1], params[2], ...
    as free numerical coefficients in any expression of r. Do NOT redefine params.
    """
    e   = params[0]
    a   = params[1]
    r_e = params[2]
    return a * np.exp(-(r - r_e)**2) + e * (r - r_e)**2


# Rank 6  |  score: -0.354064  |  iteration: 105
def function(r: float, params=[-20, -20, -1.4133]) -> float:
    """
    IMPORTANT: write ONLY the body. Use params[0], params[1], params[2], ...
    as free numerical coefficients in any expression of r. Do NOT redefine params.
    """
    e   = params[0]
    a   = params[1]
    r_e = params[2]
    return a * np.exp(-(r - r_e)**2) + e * (r - r_e)**2


# Rank 7  |  score: -0.354313  |  iteration: 104
def function(r: float, params=[-20, -20, -1.41269]) -> float:
    """
    IMPORTANT: write ONLY the body. Use params[0], params[1], params[2], ...
    as free numerical coefficients in any expression of r. Do NOT redefine params.
    """
    e   = params[0]
    a   = params[1]
    r_e = params[2]
    return a * np.exp(-(r - r_e)**2) + e * (r - r_e)**2 + 10


# Rank 8  |  score: -0.355427  |  iteration: 108
def function(r: float, params=[-20, -20, 1.56278]) -> float:
    """
    IMPORTANT: write ONLY the body. Use params[0], params[1], params[2], ...
    as free numerical coefficients in any expression of r. Do NOT redefine params.
    """
    e   = params[0]
    a   = params[1]
    r_e = params[2]
    return e * (r - r_e) ** 2 + a * (r - r_e) ** 4 - 0.5 * (r - r_e) ** 6


# Rank 9  |  score: -0.355427  |  iteration: 126
def function(r: float, params=[-20, -20, 1.56278]) -> float:
    """
    IMPORTANT: write ONLY the body. Use params[0], params[1], params[2], ...
    as free numerical coefficients in any expression of r. Do NOT redefine params.
    """
    e = params[0]
    a = params[1]
    r_e = params[2]
    return e * (r - r_e) ** 2 + a * (r - r_e) ** 4 - 0.5 * (r - r_e) ** 6


# Rank 10  |  score: -0.355427  |  iteration: 127
def function(r: float, params=[-20, -20, 1.56278]) -> float:
    """
    IMPORTANT: write ONLY the body. Use params[0], params[1], params[2], ...
    as free numerical coefficients in any expression of r. Do NOT redefine params.
    """
    e   = params[0]
    a   = params[1]
    r_e = params[2]
    return e * (r - r_e)**2 + a * (r - r_e)**4 - 0.5 * (r - r_e)**6


