import numpy as np 

@funsearch.evolve
def potential_priority(r: float, epsilon: float, sigma: float) -> float:
  """Priority for how 'good' a potential value is at distance r."""
  return 1/r 

@funsearch.run
def evaluate(priority_func, distances: list[float]) -> float:
  """Analogous to cap set's evaluate()."""
  epsilon = 1.0
  sigma = 1.0
  scores = [priority_func(r, epsilon, sigma) for r in distances]
  return np.mean(scores)  
