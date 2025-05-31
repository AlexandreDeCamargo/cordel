import numpy as np
from scipy.optimize import minimize


def loss(optim_params, potential_func, distances, target):
    candidate = np.array([potential_func(r, optim_params) for r in distances])
    return np.sqrt(np.mean((candidate - target)**2))
    
@funsearch.run
def evaluate(potential_func, distances: np.ndarray, params: list[float]) -> float:
    """Optimizes both the potential function and LJ parameters epsilon and sigma."""
    # epsilon, sigma = params  # Unpack the parameters being optimized
    epsilon = 1.0
    sigma = 1.0 
    # Calculate target with current parameters
    target = 4 * epsilon * ((sigma / distances)**12 - (sigma / distances)**6)
    
    
    res = minimize(
        loss,  # The standalone loss function
        params,
        args=(potential_func, distances, target),  # Pass additional arguments
        method='Nelder-Mead',
        tol=1e-6
    )
    
    # Calculate candidate values
    candidate = np.array([potential_func(r, res.x) for r in distances])
    rmse = np.sqrt(np.mean((candidate - target)**2))
    return -rmse,res.x

@funsearch.evolve
def potential(r: np.array, params:float) -> float:
    a = params[0]
    b = params[1]
    return r**2 



