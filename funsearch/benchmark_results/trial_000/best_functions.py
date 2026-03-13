# FunSearch best functions
# Updated: 2026-02-27 21:14:09  |  evaluations: 92  |  best score: -0.104110

import numpy as np


# Rank 1  |  score: -0.104110  |  iteration: 89
def potential(r: float, e: float = 0.360216, a: float = 1.31079, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return (e / (a ** 2)) * (r - r_e) ** 4 - e * (np.log(r / r_e) - 1) ** 2 - 0.01 * (r - r_e) ** 6 + 0.0005 * (r - r_e) ** 8


# Rank 2  |  score: -0.108742  |  iteration: 58
def potential(r: float, e: float = 0.365107, a: float = 1.28145, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return (e / (a ** 2)) * (r - r_e) ** 4 - e * (np.log(r / r_e) - 1) ** 2 - 0.01 * (r - r_e) ** 6


# Rank 3  |  score: -0.108742  |  iteration: 73
def potential(r: float, e: float = 0.365107, a: float = 1.28145, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return (e / (a ** 2)) * (r - r_e) ** 4 - e * (np.log(r / r_e) - 1) ** 2 - 0.01 * (r - r_e) ** 6


# Rank 4  |  score: -0.108742  |  iteration: 90
def potential(r: float, e: float = 0.365107, a: float = 1.28145, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return (e / (a ** 2)) * (r - r_e) ** 4 - e * (np.log(r / r_e) - 1) ** 2 - 0.01 * (r - r_e) ** 6


# Rank 5  |  score: -0.108742  |  iteration: 91
def potential(r: float, e: float = 0.365107, a: float = 1.28145, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return (e / (a ** 2)) * (r - r_e) ** 4 - e * (np.log(r / r_e) - 1) ** 2 - 0.01 * (r - r_e) ** 6


# Rank 6  |  score: -0.108742  |  iteration: 92
def potential(r: float, e: float = 0.365107, a: float = 1.28145, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return (e / (a ** 2)) * (r - r_e) ** 4 - e * (np.log(r / r_e) - 1) ** 2 - 0.01 * (r - r_e) ** 6


# Rank 7  |  score: -0.110601  |  iteration: 72
def potential(r: float, e: float = 0.366015, a: float = 1.27616, r_e: float = 2.49876) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return (e / (a ** 2)) * (r - r_e) ** 4 - e * (np.log(r / r_e) - 1) ** 2 - 0.01 * (r - r_e) ** 6 - 0.0001 * (r - r_e) ** 8


# Rank 8  |  score: -0.114198  |  iteration: 50
def potential(r: float, e: float = 0.34651, a: float = 1.43975, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return (e / (a ** 2)) * (r - r_e) ** 4 - e * (np.log(r / r_e) - 1) ** 2


# Rank 9  |  score: -0.114198  |  iteration: 57
def potential(r: float, e: float = 0.34651, a: float = 1.43975, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return (e / (a ** 2)) * (r - r_e) ** 4 - e * (np.log(r / r_e) - 1) ** 2


# Rank 10  |  score: -0.114198  |  iteration: 71
def potential(r: float, e: float = 0.34651, a: float = 1.43975, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return (e / (a ** 2)) * (r - r_e) ** 4 - e * (np.log(r / r_e) - 1) ** 2


