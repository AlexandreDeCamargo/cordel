# FunSearch best functions
# Updated: 2026-02-27 21:24:24  |  evaluations: 89  |  best score: -0.206093

import numpy as np


# Rank 1  |  score: -0.206093  |  iteration: 7
def potential(r: float, e: float = 0.174399, a: float = 3.18867, r_e: float = 1.56957) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * ((r - r_e) ** 2 - a)


# Rank 2  |  score: -0.206093  |  iteration: 17
def potential(r: float, e: float = 0.174399, a: float = 3.18867, r_e: float = 1.56957) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * ((r - r_e) ** 2 - a)


# Rank 3  |  score: -0.206093  |  iteration: 18
def potential(r: float, e: float = 0.174399, a: float = 3.18867, r_e: float = 1.56957) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * ((r - r_e) ** 2 - a)


# Rank 4  |  score: -0.206093  |  iteration: 19
def potential(r: float, e: float = 0.174399, a: float = 3.18867, r_e: float = 1.56957) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * ((r - r_e) ** 2 - a)


# Rank 5  |  score: -0.322319  |  iteration: 32
def potential(r: float, e: float = 0.131075, a: float = 0.930155, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (r - r_e) ** 2 + a * np.log(r / r_e) + (a / r_e) * np.cos(np.pi * r / r_e)


# Rank 6  |  score: -0.322319  |  iteration: 63
def potential(r: float, e: float = 0.131075, a: float = 0.930155, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (r - r_e) ** 2 + a * np.log(r / r_e) + (a / r_e) * np.cos(np.pi * r / r_e)


# Rank 7  |  score: -0.322319  |  iteration: 65
def potential(r: float, e: float = 0.131075, a: float = 0.930155, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (r - r_e) ** 2 + a * np.log(r / r_e) + (a / r_e) * np.cos(np.pi * r / r_e)


# Rank 8  |  score: -0.322319  |  iteration: 66
def potential(r: float, e: float = 0.131075, a: float = 0.930155, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (r - r_e) ** 2 + a * np.log(r / r_e) + (a / r_e) * np.cos(np.pi * r / r_e)


# Rank 9  |  score: -0.322319  |  iteration: 71
def potential(r: float, e: float = 0.131075, a: float = 0.930155, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (r - r_e) ** 2 + a * np.log(r / r_e) + (a / r_e) * np.cos(np.pi * r / r_e)


# Rank 10  |  score: -0.322319  |  iteration: 72
def potential(r: float, e: float = 0.131075, a: float = 0.930155, r_e: float = 2.5) -> float:
    """Interatomic potential to optimise.

    Args:
        r:   Scalar inter-atomic distance (r > 0).
        e:   Well depth       — optimised each round.
        a:   Width parameter  — optimised each round.
        r_e: Equilibrium distance — optimised each round.

    The defaults shown here are the best values found so far.
    Build on forms where the defaults have stabilised — those are converging.
    """
    return e * (r - r_e) ** 2 + a * np.log(r / r_e) + (a / r_e) * np.cos(np.pi * r / r_e)


