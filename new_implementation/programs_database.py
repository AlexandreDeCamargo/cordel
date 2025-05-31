# Copyright 2023 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""A programs database that implements the evolutionary algorithm."""
from collections.abc import Mapping, Sequence
import copy
import dataclasses
import time
from typing import Any,Union

from absl import logging
import numpy as np
import scipy

import code_manipulation
import config as config_lib

import profil

import json

Signature = tuple[float, ...]
ScoresPerTest = Mapping[Any, float]





def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
  """Returns the tempered softmax of 1D finite `logits`."""
  if not np.all(np.isfinite(logits)):
    non_finites = set(logits[~np.isfinite(logits)])
    raise ValueError(f'`logits` contains non-finite value(s): {non_finites}')
  if not np.issubdtype(logits.dtype, np.floating):
    logits = np.array(logits, dtype=np.float32)

  result = scipy.special.softmax(logits / temperature, axis=-1)
  # Ensure that probabilities sum to 1 to prevent error in `np.random.choice`.
  index = np.argmax(result)

  result[index] = 1 - np.sum(result[0:index]) - np.sum(result[index+1:])
  return result


# def _reduce_score(scores_per_test: ScoresPerTest) -> float:
#   """Reduces per-test scores into a single score."""
#   return scores_per_test[list(scores_per_test.keys())[-1]]
def _reduce_score(scores_per_test: ScoresPerTest) -> float:
    # Example: Use mean of all test scores
    return np.mean(list(scores_per_test.values()))

def _get_signature(scores_per_test: ScoresPerTest) -> Signature:
  """Represents test scores as a canonical signature."""
  return tuple(scores_per_test[k] for k in sorted(scores_per_test.keys()))


@dataclasses.dataclass(frozen=True)
class Prompt:
  """A prompt produced by the ProgramsDatabase, to be sent to Samplers.

  Attributes:
    code: The prompt, ending with the header of the function to be completed.
    version_generated: The function to be completed is `_v{version_generated}`.
    island_id: Identifier of the island that produced the implementations
       included in the prompt. Used to direct the newly generated implementation
       into the same island.
  """
  code: str
  version_generated: int
  island_id: int


class ProgramsDatabase:
  """A collection of programs, organized as islands."""

  def __init__(
      self,
      config: config_lib.ProgramsDatabaseConfig,
      template: code_manipulation.Program,
      function_to_evolve: str,
  ) -> None:
    self._config: config_lib.ProgramsDatabaseConfig = config
    self._template: code_manipulation.Program = template
    self._function_to_evolve: str = function_to_evolve

    # Initialize empty islands.
    self._islands: list[Island] = []
    for _ in range(config.num_islands):
      self._islands.append(
          Island(template, function_to_evolve, config.functions_per_prompt,
                 config.cluster_sampling_temperature_init,
                 config.cluster_sampling_temperature_period))
    self._best_score_per_island: list[float] = (
        [-float('inf')] * config.num_islands)
    self._best_program_per_island: list[code_manipulation.Function | None] = (
        [None] * config.num_islands)
    self._best_scores_per_test_per_island: list[ScoresPerTest | None] = (
        [None] * config.num_islands)

    self._last_reset_time: float = time.time()

  def get_prompt(self) -> Prompt:
    """Returns a prompt containing implementations from one chosen island."""
    island_id = np.random.randint(len(self._islands))
    
    code, version_generated = self._islands[island_id].get_prompt() 
 
    return Prompt(code, version_generated, island_id)

  def _register_program_in_island(
      self,
      program: code_manipulation.Function,
      island_id: int,
      scores_per_test: ScoresPerTest,
      params_per_test, 
      **kwargs 
  ) -> None:
    """Registers `program` in the specified island."""
    self._islands[island_id].register_program(program, scores_per_test, params_per_test)
    score = _reduce_score(scores_per_test)
    params = np.array(params_per_test)
    # print(params)
    if score > self._best_score_per_island[island_id]:
      self._best_program_per_island[island_id] = program
      self._best_scores_per_test_per_island[island_id] = scores_per_test
      self._best_score_per_island[island_id] = score
      logging.info('Best score of island %d increased to %s with params %s', 
             island_id, score, str(params))
    
    profiler: profil.Profiler = kwargs.get('profiler', None)
    if profiler:
        global_sample_nums = kwargs.get('global_sample_nums', None)
        sample_time = kwargs.get('sample_time', None)
        evaluate_time = kwargs.get('evaluate_time', None)
        program.score = score
        program.global_sample_nums = global_sample_nums
        program.sample_time = sample_time
        program.evaluate_time = evaluate_time
        profiler.register_function(program)

  def register_program(
      self,
      program: code_manipulation.Function,
      island_id: int | None,
      scores_per_test: ScoresPerTest,
      params_per_test, 
      **kwargs, 
  ) -> None:
    print('register')
    # print(params_per_test)
    """Registers `program` in the database."""
    # In an asynchronous implementation we should consider the possibility of
    # registering a program on an island that had been reset after the prompt
    # was generated. Leaving that out here for simplicity.
    
    if island_id is None:
      # This is a program added at the beginning, so adding it to all islands.
      for island_id in range(len(self._islands)):
        self._register_program_in_island(program, island_id, scores_per_test,params_per_test,**kwargs )
    else:
        self._register_program_in_island(program, island_id, scores_per_test,params_per_test,**kwargs )

    # Check whether it is time to reset an island.
    # print('time', time.time())
    # print('time_last_reset', self._last_reset_time)
    # print('config_ time', self._config.reset_period)
    # print('dif_time',time.time() - self._last_reset_time)
    if (time.time() - self._last_reset_time > self._config.reset_period):
      # print('aa')
      self._last_reset_time = time.time()
      self.reset_islands()

  def reset_islands(self) -> None:
    """Resets the weaker half of islands."""
    # print('reset')
    # We sort best scores after adding minor noise to break ties.
    indices_sorted_by_score: np.ndarray = np.argsort(
        self._best_score_per_island +
        np.random.randn(len(self._best_score_per_island)) * 1e-6)
    num_islands_to_reset = self._config.num_islands // 2
    reset_islands_ids = indices_sorted_by_score[:num_islands_to_reset]
    keep_islands_ids = indices_sorted_by_score[num_islands_to_reset:]
    for island_id in reset_islands_ids:
      self._islands[island_id] = Island(
          self._template,
          self._function_to_evolve,
          self._config.functions_per_prompt,
          self._config.cluster_sampling_temperature_init,
          self._config.cluster_sampling_temperature_period)
      self._best_score_per_island[island_id] = -float('inf')
      founder_island_id = np.random.choice(keep_islands_ids)
      founder = self._best_program_per_island[founder_island_id]
      founder_scores = self._best_scores_per_test_per_island[founder_island_id]
      self._register_program_in_island(founder, island_id, founder_scores)
  
  # def print_all_scored_functions(self):
  #   """Prints all functions that received scores."""
  #   print("\n" + "="*60)
  #   print("SCORED FUNCTIONS:")

  #   for island in self._islands:
  #       for sig, cluster in island._clusters.items():
  #           print(f"\nScore: {cluster.score}")
  #           print(str(cluster.sample_program()))
  #           print("-"*40)
    
  #   print("="*60)

  # def print_all_scored_functions(self, json_file=None):
  #   """Prints all scored functions and optionally saves to JSON."""
  #   print("\n" + "="*60)
  #   print("SCORED FUNCTIONS:")
    
  #   if json_file:
  #       scored_data = []
    
  #   for island in self._islands:
  #       for sig, cluster in island._clusters.items():
  #           func_str = str(cluster.sample_program())
  #           print(f"\nScore: {cluster.score}")
  #           print(func_str)
  #           print("-"*40)
            
  #           if json_file:
  #               scored_data.append({
  #                   "score": cluster.score,
  #                   "function": func_str
  #               })
    
  #   print("="*60)
    
  #   if json_file:
  #       import json
  #       with open(json_file, 'w') as f:
  #           json.dump(scored_data, f, indent=4)
  #       print(f"\nSaved {len(scored_data)} functions to {json_file}")

  def print_all_scored_functions(self, json_file=None):
    """Prints all scored functions organized by island, with optional JSON output.
    
    Args:
        json_file: If provided, saves all scored functions to this JSON file.
                  The output includes island IDs, function scores, and code.
    """
    print("\n" + "="*60)
    print("SCORED FUNCTIONS BY ISLAND:")
    
    if json_file:
        scored_data = {
            "islands": [],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_functions": sum(len(island._clusters) for island in self._islands)
        }
    
    for island_id, island in enumerate(self._islands):
        print(f"\nISLAND {island_id} ({len(island._clusters)} functions):")
        
        island_data = {
            "island_id": island_id,
            "num_functions": len(island._clusters),
            "best_score": max(cluster.score for cluster in island._clusters.values()) 
                          if island._clusters else None,
            "functions": []
        }
        
        # Sort clusters by score (descending)
        sorted_clusters = sorted(
            island._clusters.items(),
            key=lambda x: x[1].score,
            reverse=True
        )
        
        for sig, cluster in sorted_clusters:
            program = cluster.sample_program()
            func_str = str(program)
            
            # Print to console
            print(f"\nScore: {cluster.score:.4f}")
            print(f"Params: {cluster.params}")
            print(f"Program length: {len(func_str)} chars")
            print(func_str)
            print("-"*40)
            
            # Prepare for JSON output
            if json_file:
                island_data["functions"].append({
                    "score": float(cluster.score),
                    "params": cluster.params,
                    "code": func_str,
                    "program_length": len(func_str),
                    "num_variants": len(cluster._programs)
                })
        
        if json_file:
            scored_data["islands"].append(island_data)
    
    print("="*60)
    print(f"TOTAL FUNCTIONS: {sum(len(island._clusters) for island in self._islands)}")
    
    # Save to JSON if requested
    if json_file:
        try:
            with open(json_file, 'w') as f:
                json.dump(scored_data, f, indent=2)
            print(f"\nSaved {sum(len(island._clusters) for island in self._islands)} "
                  f"functions to {json_file}")
        except Exception as e:
            print(f"\nFailed to save JSON: {str(e)}")
  
  # def print_top_functions(self, n: int = 3):
  #   """Prints the top N scoring functions across all islands."""
  #   all_functions = []
    
  #   # Collect all functions from all islands
  #   for island in self._islands:
  #       if island._clusters:
  #           for cluster in island._clusters.values():
  #               all_functions.append((
  #                   cluster.score,
  #                   cluster.sample_program()
  #               ))
    
  #   # Sort by score (descending) and take top N
  #   top_functions = sorted(all_functions, key=lambda x: x[0], reverse=True)[:n]
    
  #   print("\n" + "="*60)
  #   print(f"TOP {n} FUNCTIONS:")
  #   for i, (score, func) in enumerate(top_functions, 1):
  #       print(f"\n#{i} (Score: {score:.4f}):")
  #       print(str(func))
  #   print("="*60)

class Island:
  """A sub-population of the programs database."""

  def __init__(
      self,
      template: code_manipulation.Program,
      function_to_evolve: str,
      functions_per_prompt: int,
      cluster_sampling_temperature_init: float,
      cluster_sampling_temperature_period: int,
  ) -> None:
    self._template: code_manipulation.Program = template
    self._function_to_evolve: str = function_to_evolve
    self._functions_per_prompt: int = functions_per_prompt
    self._cluster_sampling_temperature_init = cluster_sampling_temperature_init
    self._cluster_sampling_temperature_period = (
        cluster_sampling_temperature_period)

    self._clusters: dict[Signature, Cluster] = {}
    self._num_programs: int = 0

  def register_program(
      self,
      program: code_manipulation.Function,
      scores_per_test: ScoresPerTest,
      params_per_test
  ) -> None:
    """Stores a program on this island, in its appropriate cluster."""
    signature = _get_signature(scores_per_test)
    params = str(params_per_test)
    if signature not in self._clusters:
      score = _reduce_score(scores_per_test)
      self._clusters[signature] = Cluster(score,params, program)
    else:
      self._clusters[signature].register_program(program)
    self._num_programs += 1

  def get_prompt(self) -> tuple[str, int]:
    """Constructs a prompt containing functions from this island."""
    signatures = list(self._clusters.keys())
   
    # print(signatures)
    cluster_scores = np.array(
        [self._clusters[signature].score for signature in signatures])

     
    # Convert scores to probabilities using softmax with temperature schedule.
    period = self._cluster_sampling_temperature_period
    
    temperature = self._cluster_sampling_temperature_init * (
        1 - (self._num_programs % period) / period)
    
    # print(cluster_scores)
    # print(signatures)
    # print(temperature)
    # assert 0 
  
    probabilities = _softmax(cluster_scores, temperature)
    
    # At the beginning of an experiment when we have few clusters, place fewer
    # programs into the prompt.
    functions_per_prompt = min(len(self._clusters), self._functions_per_prompt)

    idx = np.random.choice(
        len(signatures), size=functions_per_prompt, p=probabilities)
    chosen_signatures = [signatures[i] for i in idx]
    implementations = []
    scores = []
    for signature in chosen_signatures:
      cluster = self._clusters[signature]
      implementations.append(cluster.sample_program())
      scores.append(cluster.score)

    indices = np.argsort(scores)
    # print('indices',indices)
    sorted_implementations = [implementations[i] for i in indices]
    version_generated = len(sorted_implementations) + 1
    # print('sorted_implementations',sorted_implementations)
    # print(self._generate_prompt(sorted_implementations))
    return self._generate_prompt(sorted_implementations), version_generated
    
  
  

  def _generate_prompt(
      self,
      implementations: Sequence[code_manipulation.Function]) -> str:
    """Creates a prompt containing a sequence of function `implementations`."""
    # for impl in implementations:
    #     if isinstance(impl, str):
    #         print(impl)
    #         assert 0 
    #         raise ValueError(f"Expected Function, got string: {impl}")
    implementations = copy.deepcopy(implementations)  # We will mutate these.
    # print('implementations',implementations)
    # print('implementations',implementations)
    # assert 0 
    # Format the names and docstrings of functions to be included in the prompt.
    
    versioned_functions: list[code_manipulation.Function] = []
    for i, implementation in enumerate(implementations):
     
      new_function_name = f'{self._function_to_evolve}_v{i}'
      implementation.name = new_function_name
      
      # Update the docstring for all subsequent functions after `_v0`.
      if i >= 1:
        # implementation.docstring = (
        #     f'    """Improved version of `{self._function_to_evolve}_v{i - 1}`."""')
        implementation.docstring = (f'Improved version of `{self._function_to_evolve}_v{i - 1}`.')
        # implementation.docstring =()
        
      # If the function is recursive, replace calls to itself with its new name.
      implementation = code_manipulation.rename_function_calls(
          str(implementation), self._function_to_evolve, new_function_name)
      versioned_functions.append(
          code_manipulation.text_to_function(implementation))

    # Create the header of the function to be generated by the LLM.
    next_version = len(implementations)
    new_function_name = f'{self._function_to_evolve}_v{next_version}'
    header = dataclasses.replace(
        implementations[-1],
        name=new_function_name,
        body='',
        docstring=('Improved version of'
           f'`{self._function_to_evolve}_v{next_version - 1}`.'),
    )
    versioned_functions.append(header)
    
    # Replace functions in the template with the list constructed here.
    prompt = dataclasses.replace(self._template, functions=versioned_functions)
    # print('prompt',str(prompt))
    return str(prompt)



class Cluster:
  """A cluster of programs on the same island and with the same Signature."""

  def __init__(self, score: float, params, implementation: code_manipulation.Function):
    self._score = score
    self._programs: list[code_manipulation.Function] = [implementation]
    self._lengths: list[int] = [len(str(implementation))]
    self._params = params

  @property
  def score(self) -> float:
    """Reduced score of the signature that this cluster represents."""
    return self._score
  
  @property 
  def params(self): 
     return self._params

  def register_program(self, program: code_manipulation.Function) -> None:
    """Adds `program` to the cluster."""
    self._programs.append(program)
    self._lengths.append(len(str(program)))

  def sample_program(self) -> code_manipulation.Function:
    """Samples a program, giving higher probability to shorther programs."""
    normalized_lengths = (np.array(self._lengths) - min(self._lengths)) / (
        max(self._lengths) + 1e-6)
    probabilities = _softmax(-normalized_lengths, temperature=1.0)
    return np.random.choice(self._programs, p=probabilities)
  
  