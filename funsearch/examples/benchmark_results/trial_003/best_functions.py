# FunSearch best functions
# Updated: 2026-02-27 21:29:53  |  evaluations: 93  |  best score: -0.410876

import numpy as np


# Rank 1  |  score: -0.410876  |  iteration: 81
def potential(r: float, e: float = 0.1, a: float = 5, r_e: float = 0.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a ** 2 / (a ** 2 - 3)) * ((r - r_e) / a) ** 2


# Rank 2  |  score: -0.572350  |  iteration: 3
def potential(r: float, e: float = 0.1, a: float = 1.02142, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * np.exp(-(r - r_e) / 0.5))


# Rank 3  |  score: -0.572350  |  iteration: 24
def potential(r: float, e: float = 0.1, a: float = 1.02142, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * np.exp(-(r - r_e) / 0.5))


# Rank 4  |  score: -0.572350  |  iteration: 25
def potential(r: float, e: float = 0.1, a: float = 1.02142, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * np.exp(-(r - r_e) / 0.5))


# Rank 5  |  score: -0.572350  |  iteration: 26
def potential(r: float, e: float = 0.1, a: float = 1.02142, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * np.exp(-(r - r_e) / 0.5))


# Rank 6  |  score: -0.572350  |  iteration: 27
def potential(r: float, e: float = 0.1, a: float = 1.02142, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * np.exp(-(r - r_e) / 0.5))


# Rank 7  |  score: -0.572350  |  iteration: 32
def potential(r: float, e: float = 0.1, a: float = 1.02142, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * np.exp(-(r - r_e) / 0.5))


# Rank 8  |  score: -0.572350  |  iteration: 33
def potential(r: float, e: float = 0.1, a: float = 1.02142, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * np.exp(-(r - r_e) / 0.5))


# Rank 9  |  score: -0.572350  |  iteration: 34
def potential(r: float, e: float = 0.1, a: float = 1.02142, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * np.exp(-(r - r_e) / 0.5))


# Rank 10  |  score: -0.572350  |  iteration: 35
def potential(r: float, e: float = 0.1, a: float = 1.02142, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * np.exp(-(r - r_e) / 0.5))


