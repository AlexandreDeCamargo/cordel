import numpy as np
from scipy.optimize import minimize


def make_loss(potential_func, distances, target):
    """Factory function to create a loss function with fixed parameters."""
    def loss(optim_params):
        candidate = np.array([potential_func(r, optim_params) for r in distances])
        return np.sqrt(np.mean((candidate - target)**2))
    return loss

def evaluate(potential_func, distances: np.ndarray, params: list[float]) -> float:
    epsilon = 1.0
    sigma = 1.0
    target = 4 * epsilon * ((sigma / distances)**12 - (sigma / distances)**6)
    
    # Create the loss function once
    loss = make_loss(potential_func, distances, target)
    
    # Optimize
    res = minimize(loss, params, method='Nelder-Mead', tol=1e-6)
    optimized_params = res.x
    
    # Calculate RMSE with optimized params
    candidate = np.array([potential_func(r, optimized_params) for r in distances])
    rmse = np.sqrt(np.mean((candidate - target)**2))
    return -rmse  # Negative for maximization

def potential(r: np.array, params:float) -> float:
  a = 0.0 
  b = 0.0
  return r**2 

print(evaluate(potential, np.linspace(.8, 4, 500), [1.0, 1.0]))

