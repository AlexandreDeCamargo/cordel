"""A single-threaded implementation of the FunSearch pipeline."""
from collections.abc import Sequence
from typing import Any

import code_manipulation
import config as config_lib
import programs_database

import sampler
import evaluator

import time
import numpy as np

import profil

import os 

output_dir = "/Users/alexandre/Projects/funsearch_llm/saved_scored"

# Create directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

def _extract_function_names(specification: str) -> tuple[str, str]:
  """Returns the name of the function to evolve and of the function to run."""
  run_functions = list(
      code_manipulation.yield_decorated(specification, 'funsearch', 'run'))
  if len(run_functions) != 1:
    raise ValueError('Expected 1 function decorated with `@funsearch.run`.')
  evolve_functions = list(
      code_manipulation.yield_decorated(specification, 'funsearch', 'evolve'))
  if len(evolve_functions) != 1:
    raise ValueError('Expected 1 function decorated with `@funsearch.evolve`.')
  return evolve_functions[0], run_functions[0]

def run_lennard_jones():
    # Load your specification
    with open('/Users/alexandre/Projects/funsearch_llm/new_implementation/lenard_jones_spec.py', 'r') as f:
        specification = f.read()
    # print(specification)
 
    # print(specification)
    # assert 0 
    # Define test inputs
    inputs = [(np.linspace(.8, 4., 2000))]
    params = 1.0, 0.0  

    # inputs = [
    #     (np.linspace(0.8, 4, 50), 1.0, 1.0),  # Default LJ
    #     (np.linspace(0.8, 4, 50), 0.5, 1.2),  # Variant 1
    #     (np.linspace(0.8, 4, 50), 1.5, 0.8),  # Variant 2
    # ]
    
    # Theoretical LJ potential values
    epsilon = 1.0
    sigma = 1.0
    target_potentials = [
        4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)
        for r in inputs
    ]

    target_r = np.linspace(0.9, 2.5, 100)
    target_potential = 4 * 1.0 * ((1.0 / target_r) ** 12 - (1.0 / target_r) ** 6)
    
    # Create a proper Config instance
    config = config_lib.Config()  # This will use all default values
    
    
    main(specification, inputs, params, config)
    


def main(specification: str, inputs: Sequence[Any], params, config: config_lib.Config, 
         max_sample_nums: int = 1000, 
         timeout: int = 120,log_dir='/Users/alexandre/Projects/funsearch_llm/logs',**kwargs):
  """Launches a FunSearch experiment."""
  function_to_evolve, function_to_run = _extract_function_names(specification)
  # print(function_to_evolve)
  # print(function_to_run)
  # assert 0 

  template = code_manipulation.text_to_program(specification)
  database = programs_database.ProgramsDatabase(
      config.programs_database, template, function_to_evolve)
  
  profiler = profil.Profiler(log_dir)
  
  # print(log_dir)
  # assert 0 
  time_ = 30
  evaluators = []
  for _ in range(config.num_evaluators):
    evaluators.append(evaluator.Evaluator(
        database,
        template,
        function_to_evolve,
        function_to_run,
        inputs,
        params,
        timeout_seconds = time_
      ))
  
  # We send the initial implementation to be analysed by one of the evaluators.
  initial = template.get_function(function_to_evolve).body
  
  evaluators[0].analyse(initial, island_id=None, version_generated=None)
  

  samplers = [sampler.Sampler(database, evaluators, config.samples_per_prompt,max_sample_nums)
              for _ in range(config.num_samplers)]
  for i, s in enumerate(samplers):
        s.sample(profiler=profiler)
        
        # Print to console (original behavior)
        database.print_all_scored_functions()
        
        # Save to JSON file with iteration number
        json_path = os.path.join(output_dir, f"scored_functions_iter_{i}.json")
        database.print_all_scored_functions(json_file=json_path)

#   for s in samplers:
#       # print(s)
#       s.sample(profiler=profiler)
#       database.print_all_scored_functions()
      
if __name__ == "__main__":
    run_lennard_jones()