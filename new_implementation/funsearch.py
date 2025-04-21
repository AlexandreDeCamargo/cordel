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
    inputs = [
        np.linspace(-1, 1, 50),  # Dense sampling near minimum
        # np.linspace(1.2, 2.5, 50),   # Attractive tail region
        # np.linspace(0.7, 0.85, 20)   # Strong repulsive region
    ]
    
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
    
    
    main(specification, inputs, config)
    


def main(specification: str, inputs: Sequence[Any], config: config_lib.Config, 
         max_sample_nums: int = 4, 
         timeout: int = 120):
  """Launches a FunSearch experiment."""
  function_to_evolve, function_to_run = _extract_function_names(specification)
  # print(function_to_evolve)
  # print(function_to_run)
  # assert 0 

  template = code_manipulation.text_to_program(specification)
  database = programs_database.ProgramsDatabase(
      config.programs_database, template, function_to_evolve)
  time_ = 30
  evaluators = []
  for _ in range(config.num_evaluators):
    evaluators.append(evaluator.Evaluator(
        database,
        template,
        function_to_evolve,
        function_to_run,
        inputs,
        timeout_seconds = time_
      ))
  
  # We send the initial implementation to be analysed by one of the evaluators.
  initial = template.get_function(function_to_evolve).body
  # initial = template.get_function(function_to_evolve)
  initial_scores = {}
  for test_case in inputs:
    test_output, runs_ok = evaluators[0]._sandbox.run(
        program=str(template),
        function_to_run=function_to_run,
        function_to_evolve=function_to_evolve,
        inputs=test_case,
        timeout_seconds=time_
    )
     
    initial_scores[tuple(test_case)] = test_output if runs_ok else -np.inf

    # print(f"Raw scores: {initial_scores}")
    
    database.register_program(
        program=initial,
        island_id=None,
        scores_per_test=initial_scores  # Use actual scores
    )

  # initial_scores = {}
  # for test_case in inputs:
  #   # Convert list to tuple to use as dictionary key
  #   test_key = tuple(test_case)
  #   # Initial score (will be properly evaluated later)
  #   initial_scores[test_key] = 0.0
    
    # Register properly with test scores
  # database.register_program(
  #     program=initial,  # Pass the full function object
  #     island_id=None,
  #     scores_per_test={tuple(inputs[0]): 0.0}  # Using first input as key
  # )
  
  # Verify registration worked
  assert len(database._islands[0]._clusters) > 0

  
  #print(initial)
  # dummy_scores = {tuple(inputs[0]): 0.0}  # Using first input as key
  # database.register_program(initial, None, dummy_scores)
  # print(len(database._islands[0]._clusters))
    # Verify registration
  # if len(database._islands[0]._clusters) == 0:
        # raise RuntimeError("Initial function failed to register in database")
  
  evaluators[0].analyse(initial, island_id=None, version_generated=None)
  

  samplers = [sampler.Sampler(database, evaluators, config.samples_per_prompt,max_sample_nums)
              for _ in range(config.num_samplers)]

  for s in samplers:
      # print(s)
      s.sample()
      database.print_all_scored_functions()
      
if __name__ == "__main__":
    run_lennard_jones()