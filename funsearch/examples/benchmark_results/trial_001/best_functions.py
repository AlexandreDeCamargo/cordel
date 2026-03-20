# FunSearch best functions
# Updated: 2026-02-27 21:19:25  |  evaluations: 96  |  best score: -0.274564

import numpy as np


# Rank 1  |  score: -0.274564  |  iteration: 94
def potential(r: float, e: float = 0.100702, a: float = 1.47628, r_e: float = 2.48726) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (r - r_e) ** 2 - a * np.exp(-(r / r_e) ** 4) + 1 * np.exp(-(r / r_e) ** 8)


# Rank 2  |  score: -0.366938  |  iteration: 39
def potential(r: float, e: float = 0.1, a: float = 0.5, r_e: float = 2.43759) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (r - r_e) ** 2 - a * np.exp(-(r / r_e) ** 4)


# Rank 3  |  score: -0.366938  |  iteration: 96
def potential(r: float, e: float = 0.1, a: float = 0.5, r_e: float = 2.43759) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (r - r_e) ** 2 - a * np.exp(-(r / r_e) ** 4)


# Rank 4  |  score: -0.378723  |  iteration: 84
def potential(r: float, e: float = 0.370128, a: float = 0.5, r_e: float = 1.06676) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * ((a * (r - r_e)) ** 2 - (1 / (1 + np.exp(-(a * (r - r_e))))))


# Rank 5  |  score: -0.447571  |  iteration: 95
def potential(r: float, e: float = 0.1, a: float = 0.5, r_e: float = 2.42368) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (r - r_e) ** 2 - a * np.exp(-(r / r_e) ** 6)


# Rank 6  |  score: -0.627806  |  iteration: 13
def potential(r: float, e: float = 0.1, a: float = 0.5, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * (r - r_e))


# Rank 7  |  score: -0.627806  |  iteration: 31
def potential(r: float, e: float = 0.1, a: float = 0.5, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * (r - r_e))


# Rank 8  |  score: -0.627806  |  iteration: 92
def potential(r: float, e: float = 0.1, a: float = 0.5, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * (r - r_e))


# Rank 9  |  score: -0.638456  |  iteration: 93
def potential(r: float, e: float = 0.1, a: float = 0.5, r_e: float = 0.838018) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return (
        e
        * (r - r_e) ** 2
        - a
        * (1 + np.exp(-(r / r_e) ** 4))
        * (1 - np.exp(-(r / r_e) ** 4))
    )


# Rank 10  |  score: -0.711257  |  iteration: 75
def potential(r: float, e: float = 0.1, a: float = 0.841312, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (a * (r - r_e) ** 2 + (1 - a) * (r - r_e) * np.exp(-(r - r_e)))


