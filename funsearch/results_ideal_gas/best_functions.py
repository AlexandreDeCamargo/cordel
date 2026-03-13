# FunSearch best functions
# Updated: 2026-02-28 12:43:13  |  evaluations: 94  |  best score: -0.026945

import numpy as np


# Rank 1  |  score: -0.026945  |  iteration: 71
def formula(x0: float, x1: float, x2: float, c: float = 37.5574) -> float:
    """Find a formula that maps (x0, x1, x2) to the observed output.

    Args:
        x0: Input variable, drawn from approximately [1, 100].
        x1: Input variable, drawn from approximately [300, 400].
        x2: Input variable, drawn from approximately [1, 100].
        c:  Scalar coefficient — automatically optimised each round.

    The default shown here is the best value found so far.
    Build on forms where the default has stabilised — it is converging.
    """
    return c * (x0 ** 2 + x1) / x2 if x2 != 0 else c * x0


# Rank 2  |  score: -0.034333  |  iteration: 70
def formula(x0: float, x1: float, x2: float, c: float = 39.6392) -> float:
    """Find a formula that maps (x0, x1, x2) to the observed output.

    Args:
        x0: Input variable, drawn from approximately [1, 100].
        x1: Input variable, drawn from approximately [300, 400].
        x2: Input variable, drawn from approximately [1, 100].
        c:  Scalar coefficient — automatically optimised each round.

    The default shown here is the best value found so far.
    Build on forms where the default has stabilised — it is converging.
    """
    return c * (x0**2 + np.sqrt(x1)) / x2


# Rank 3  |  score: -0.039376  |  iteration: 28
def formula(x0: float, x1: float, x2: float, c: float = 1296.49) -> float:
    """Find a formula that maps (x0, x1, x2) to the observed output.

    Args:
        x0: Input variable, drawn from approximately [1, 100].
        x1: Input variable, drawn from approximately [300, 400].
        x2: Input variable, drawn from approximately [1, 100].
        c:  Scalar coefficient — automatically optimised each round.

    The default shown here is the best value found so far.
    Build on forms where the default has stabilised — it is converging.
    """
    return c * (np.sqrt(x0*x1)) / x2


# Rank 4  |  score: -0.039376  |  iteration: 77
def formula(x0: float, x1: float, x2: float, c: float = 1296.49) -> float:
    """Find a formula that maps (x0, x1, x2) to the observed output.

    Args:
        x0: Input variable, drawn from approximately [1, 100].
        x1: Input variable, drawn from approximately [300, 400].
        x2: Input variable, drawn from approximately [1, 100].
        c:  Scalar coefficient — automatically optimised each round.

    The default shown here is the best value found so far.
    Build on forms where the default has stabilised — it is converging.
    """
    if x2 == 0:  # prevent division by zero error
        return np.inf
    return c * (np.sqrt(x0*x1)) / x2


# Rank 5  |  score: -0.039376  |  iteration: 78
def formula(x0: float, x1: float, x2: float, c: float = 1296.49) -> float:
    """Find a formula that maps (x0, x1, x2) to the observed output.

    Args:
        x0: Input variable, drawn from approximately [1, 100].
        x1: Input variable, drawn from approximately [300, 400].
        x2: Input variable, drawn from approximately [1, 100].
        c:  Scalar coefficient — automatically optimised each round.

    The default shown here is the best value found so far.
    Build on forms where the default has stabilised — it is converging.
    """
    return c * (np.sqrt(x0*x1)) / np.maximum(x2, 1e-8)


# Rank 6  |  score: -0.039376  |  iteration: 90
def formula(x0: float, x1: float, x2: float, c: float = 1296.49) -> float:
    """Find a formula that maps (x0, x1, x2) to the observed output.

    Args:
        x0: Input variable, drawn from approximately [1, 100].
        x1: Input variable, drawn from approximately [300, 400].
        x2: Input variable, drawn from approximately [1, 100].
        c:  Scalar coefficient — automatically optimised each round.

    The default shown here is the best value found so far.
    Build on forms where the default has stabilised — it is converging.
    """
    return c * (np.sqrt(x0*x1)) / x2  # the default function as provided in the prompt


# Rank 7  |  score: -0.063532  |  iteration: 92
def formula(x0: float, x1: float, x2: float, c: float = 4600.83) -> float:
    """Find a formula that maps (x0, x1, x2) to the observed output.

    Args:
        x0: Input variable, drawn from approximately [1, 100].
        x1: Input variable, drawn from approximately [300, 400].
        x2: Input variable, drawn from approximately [1, 100].
        c:  Scalar coefficient — automatically optimised each round.

    The default shown here is the best value found so far.
    Build on forms where the default has stabilised — it is converging.
    """
    return c * (np.sqrt(x0*x1)) / (x2**2)


# Rank 8  |  score: -0.070497  |  iteration: 35
def formula(x0: float, x1: float, x2: float, c: float = 6.15311) -> float:
    """Find a formula that maps (x0, x1, x2) to the observed output.

    Args:
        x0: Input variable, drawn from approximately [1, 100].
        x1: Input variable, drawn from approximately [300, 400].
        x2: Input variable, drawn from approximately [1, 100].
        c:  Scalar coefficient — automatically optimised each round.

    The default shown here is the best value found so far.
    Build on forms where the default has stabilised — it is converging.
    """
    return (c * ((x0 + x1)/(x2 + 1)) ** 2 
            + np.sin((x0**2 + x1/4 + x2*2) / (np.pi)))


# Rank 9  |  score: -0.070497  |  iteration: 48
def formula(x0: float, x1: float, x2: float, c: float = 6.15311) -> float:
    """Find a formula that maps (x0, x1, x2) to the observed output.

    Args:
        x0: Input variable, drawn from approximately [1, 100].
        x1: Input variable, drawn from approximately [300, 400].
        x2: Input variable, drawn from approximately [1, 100].
        c:  Scalar coefficient — automatically optimised each round.

    The default shown here is the best value found so far.
    Build on forms where the default has stabilised — it is converging.
    """
    return (c * ((x0 + x1)/(x2 + 1)) ** 2 + np.sin((x0**2 + x1/4 + x2*2) / np.pi))


# Rank 10  |  score: -0.070497  |  iteration: 63
def formula(x0: float, x1: float, x2: float, c: float = 6.15311) -> float:
    """Find a formula that maps (x0, x1, x2) to the observed output.

    Args:
        x0: Input variable, drawn from approximately [1, 100].
        x1: Input variable, drawn from approximately [300, 400].
        x2: Input variable, drawn from approximately [1, 100].
        c:  Scalar coefficient — automatically optimised each round.

    The default shown here is the best value found so far.
    Build on forms where the default has stabilised — it is converging.
    """
    return  (c * ((x0 + x1)/(x2 + 1)) ** 2 
            + np.sin((x0**2 + x1/4 + x2*2) / np.pi))


