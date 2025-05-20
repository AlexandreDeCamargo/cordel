import numpy as np
@funsearch.run
def evaluate(
    potential_func, 
    distances: np.ndarray, 
    c: float = 0.0,       # Horizontal shift (distance offset)
    offset: float = 0.0,  # Vertical shift (energy offset)
) -> float:
    """
    Evaluates how well potential_func matches a shifted Lennard-Jones target.
    
    Args:
        potential_func: Your original function (e.g., `potential`)
        distances    : Input distances
        c           : Shift distances by `r → r + c` (x-axis shift)
        offset      : Add constant to target (y-axis shift)
    """
    # Shifted target: V_LJ(r + c) + offset
    shifted_distances = distances + c
    target = 4 * ((1.0 / shifted_distances)**12 - (1.0 / shifted_distances)**6) + offset
    
    # Candidate values (original potential_func)
    candidate = np.array([potential_func(r) for r in distances])
    
    # RMSE (lower = better, so return negative)
    rmse = np.sqrt(np.mean((candidate - target)**2))
    return -rmse  # Higher score = better match

@funsearch.evolve
def potential(r: np.array, epsilon: float, sigma: float, c:float, offset: float) -> float:
  return r**2  