# FunSearch best functions
# Updated: 2026-02-24 18:33:41  |  evaluations: 4  |  best score: -0.000000

import numpy as np


# Rank 1  |  score: -0.000000  |  iteration: 4
def potential(r: float, epsilon: float = 0.3, sigma: float = 0.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:       Scalar inter-atomic distance (r > 0).
        epsilon: Well-depth  — optimised each round within [0.1, 0.9].
        sigma:   Length-scale — optimised each round within [0.3, 0.7].
    """
    return 4 * epsilon * (sigma / r)**12 - 4 * epsilon * (sigma / r)**6


# Rank 2  |  score: -0.295148  |  iteration: 2
def potential(r: float, epsilon: float = 0.3, sigma: float = 0.3) -> float:
    """Interatomic potential to optimise.

    Args:
        r:       Scalar inter-atomic distance (r > 0).
        epsilon: Well-depth  — optimised each round within [0.1, 0.9].
        sigma:   Length-scale — optimised each round within [0.3, 0.7].
    """
    return (4 / r**2) * (((sigma / r)**12) - ((sigma / r)**6))


# Rank 3  |  score: -0.381403  |  iteration: 3
def potential(r: float, epsilon: float = 0.465558, sigma: float = 0.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:       Scalar inter-atomic distance (r > 0).
        epsilon: Well-depth  — optimised each round within [0.1, 0.9].
        sigma:   Length-scale — optimised each round within [0.3, 0.7].
    """
    return 4 * (epsilon / r)**12 - (4 * (epsilon / r)**6 - 2 * (epsilon / r)**3 + 1)


# Rank 4  |  score: -0.635775  |  iteration: 1
def potential(r: float, epsilon: float = 0.3, sigma: float = 0.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:       Scalar inter-atomic distance (r > 0).
        epsilon: Well-depth  — optimised each round within [0.1, 0.9].
        sigma:   Length-scale — optimised each round within [0.3, 0.7].
    """
    return r**2


