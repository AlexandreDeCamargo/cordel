import numpy as np

@funsearch.run
def evaluate(potential_func, distances: np.ndarray) -> float:
    
  target = 4 * ((1.0 / distances)**12 - (1.0 / distances)**6)
  candidate = np.array([potential_func(r) for r in distances])
  
  # Normalized RMSE
  rmse = np.sqrt(np.mean((candidate - target)**2))
  max_amplitude = np.max(np.abs(target))
  normalized_rmse = rmse / max_amplitude
  
  return -normalized_rmse

@funsearch.evolve
def potential(r: np.array) -> float:
  """Interatomic potential function.
  
  Requirements:
  - Must contain mathematical operations
  - Must return a float
  - Must use the 'r' parameter"""
  
  return r**2  