import numpy as np

@funsearch.run
def evaluate(potential_func, distances: np.ndarray, epsilon: float, sigma: float) -> float:
    
  target = 4 * epsilon * ((sigma / distances)**12 - (sigma / distances)**6)
  candidate = np.array([potential_func(r) for r in distances])
  
  # Normalized RMSE
  rmse = np.sqrt(np.mean((candidate - target)**2))
  max_amplitude = np.max(np.abs(target))
  normalized_rmse = rmse / max_amplitude
  
  return -rmse

@funsearch.evolve
def potential(r: np.array) -> float:
  return r**2  

# @funsearch.run
# def evaluate(potential_func, distances: np.ndarray) -> float:
    
#   target = 4 * ((1.0 / distances)**12 - (1.0 / distances)**6)
#   candidate = np.array([potential_func(r) for r in distances])
  
#   # Normalized RMSE
#   rmse = np.sqrt(np.mean((candidate - target)**2))
#   max_amplitude = np.max(np.abs(target))
#   normalized_rmse = rmse / max_amplitude
  
#   return -rmse

# @funsearch.evolve
# def potential(r: np.array, epsilon: float, sigma: float) -> float:
#   return r**2  