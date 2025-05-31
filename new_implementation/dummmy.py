# @funsearch.run
# def evaluate(potential_func, distances: np.array, epsilon: float, sigma: float) -> float:
#     """Evaluates potential against LJ target with given epsilon/sigma."""
#     epsilon = 1.0 
#     sigma = 1.0 
#     target = 4 * epsilon * ((sigma/distances)**12 - (sigma/distances)**6)
    
#     # Assume potential_func takes (r, parameters)
#     default_params = np.zeros(2)  # Will be evolved
#     candidate = np.array([potential_func(r, default_params) for r in distances])
    
#     rmse = np.sqrt(np.mean((candidate - target)**2))
#     return -rmse  # Minimize error

# @funsearch.evolve
# def potential(r: np.array, sigma: float) -> float:
#     return r**2  

# @funsearch.run
# def evaluate(potential_func, distances: np.ndarray, epsilon: float, sigma: float) -> float:
    
#   target = 4 * epsilon * ((sigma / distances)**12 - (sigma / distances)**6)
#   candidate = np.array([potential_func(r) for r in distances])
  
#   # Normalized RMSE
#   rmse = np.sqrt(np.mean((candidate - target)**2))
#   max_amplitude = np.max(np.abs(target))
#   normalized_rmse = rmse / max_amplitude
  
#   return -rmse

# @funsearch.evolve
# def potential(r: np.array, parameters: np.array) -> float:
#   return r**2  + parameters[0] + parameters[1]