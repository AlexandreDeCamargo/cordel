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

"""Class for evaluating programs proposed by the Sampler."""
import ast
from collections.abc import Sequence
import copy
from typing import Any

import signal
import math
import numpy as np
import sys
from typing import Any,Tuple,Type
import multiprocessing 

import contextlib

import code_manipulation
import programs_database

import time


class _FunctionLineVisitor(ast.NodeVisitor):
  """Visitor that finds the last line number of a function with a given name."""

  def __init__(self, target_function_name: str) -> None:
    self._target_function_name: str = target_function_name
    self._function_end_line: int | None = None

  def visit_FunctionDef(self, node: Any) -> None:  # pylint: disable=invalid-name
    """Collects the end line number of the target function."""
    if node.name == self._target_function_name:
      self._function_end_line = node.end_lineno
    self.generic_visit(node)

  @property
  def function_end_line(self) -> int:
    """Line number of the final line of function `target_function_name`."""
    assert self._function_end_line is not None  # Check internal correctness.
    return self._function_end_line


def _trim_function_body(generated_code: str) -> str:
  """Extracts the body of the generated function, trimming anything after it."""
  if not generated_code:
    return ''
  code = f'def fake_function_header():\n{generated_code}'
  tree = None
  # We keep trying and deleting code from the end until the parser succeeds.
  while tree is None:
    try:
      tree = ast.parse(code)
    except SyntaxError as e:
      code = '\n'.join(code.splitlines()[:e.lineno - 1])
  if not code:
    # Nothing could be saved from `generated_code`
    return ''

  visitor = _FunctionLineVisitor('fake_function_header')
  visitor.visit(tree)
  body_lines = code.splitlines()[1:visitor.function_end_line]
  return '\n'.join(body_lines) + '\n\n'

# def _trim_function_body(generated_code: str) -> str:
#   """Extracts the body of the generated function, trimming anything after it."""
#   if not generated_code:
#     return ''
#   code = f'def fake_function_header():\n{generated_code}'
#   tree = None
#   # We keep trying and deleting code from the end until the parser succeeds.
#   while tree is None:
#     try:
#       tree = ast.parse(code)
#     except SyntaxError as e:
#       code = '\n'.join(code.splitlines()[:e.lineno - 1])
#   if not code:
#     # Nothing could be saved from `generated_code`
#     return ''

#   visitor = _FunctionLineVisitor('fake_function_header')
#   visitor.visit(tree)
#   body_lines = code.splitlines()[1:visitor.function_end_line]
#   return '\n'.join(body_lines) + '\n\n'

def _sample_to_program(
        generated_code: str,
        version_generated: int | None,
        template: code_manipulation.Program,
        function_to_evolve: str,
) -> tuple[code_manipulation.Function, str]:
    """Returns the compiled generated function and the full runnable program.
    RZ: This function removes the code after the generated function body.
    """
    body = _trim_function_body(generated_code)
    if version_generated is not None:
        body = code_manipulation.rename_function_calls(
            code=body,
            source_name=f'{function_to_evolve}_v{version_generated}',
            target_name=function_to_evolve
        )

    program = copy.deepcopy(template)
    evolved_function = program.get_function(function_to_evolve)
    evolved_function.body = body
    return evolved_function, str(program)


class Sandbox:
  """Sandbox for executing generated code."""

  def run(
      self,
      program: str,
      function_to_run: str,
      test_input: str,
      timeout_seconds: int,
  ) -> tuple[Any, bool]:
    """Returns `function_to_run(test_input)` and whether execution succeeded."""
    raise NotImplementedError(
        'Must provide a sandbox for executing untrusted code.')
  


class PhysicsSandbox(Sandbox):
    """Sandbox for executing generated code with separate evolve and run functions."""

    def __init__(self, verbose=False, numba_accelerate=True):
        """
        Args:
            verbose         : Print evaluate information.
            numba_accelerate: Use numba to accelerate the evaluation.
        """
        self._verbose = verbose
        self._numba_accelerate = numba_accelerate

    def run(
            self,
            program: str,
            function_to_run: str,  # e.g., 'evaluate'
            function_to_evolve: str,  # e.g., 'lj_formula'
            inputs: Any,  # the dataset (distances in your case)
            timeout_seconds: int,
            **kwargs
    ) -> tuple[Any, bool]:
        """Returns `function_to_run(function_to_evolve, inputs)` and whether execution succeeded."""
        # Input validation
        if not program.strip() or function_to_run not in program:
            if self._verbose:
                print("⚠️ Invalid program or missing function_to_run")
            return None, False

        try:
            distances = np.clip(inputs, 0.2, 5.0)  # Numerical safety
            result_queue = multiprocessing.Queue()
            process = multiprocessing.Process(
                target=self._compile_and_run_function,
                args=(program, function_to_run, function_to_evolve, 
                     distances, self._numba_accelerate, result_queue)
            )
            process.start()
            process.join(timeout=timeout_seconds)
            
            if process.is_alive():
                if self._verbose:
                    print(f"⏱️ Process timed out after {timeout_seconds}s")
                process.terminate()
                process.join(timeout=1)
                return None, False
                
            if not result_queue.empty():
                return result_queue.get_nowait()
            return None, False
            
        except Exception as e:
            if self._verbose:
                print(f"🔥 Sandbox run error: {str(e)}")
            return None, False
    
    def _compile_and_run_function(self, program, function_to_run, function_to_evolve, inputs, 
                            numba_accelerate, result_queue):
        try:
            # Unpack inputs (must be tuple: (distances, epsilon, sigma))
            distances, epsilon, sigma = inputs  
            
            # Execute program
            namespace = {'np': np}
            exec(program, namespace)
            
            # Get functions
            evaluate_func = namespace[function_to_run]
            potential_func = namespace[function_to_evolve]
            
            # Initialize parameters (size matches potential() definition)
            default_params = 1.0
            
            # Call evaluate(potential(r, params), distances, epsilon, sigma)
            score = evaluate_func(
                lambda r: potential_func(r, default_params),  # Curried function
                distances, 
                epsilon, 
                sigma
            )
            result_queue.put((score, True))
            
        except Exception as e:
            if self._verbose:
                print(f"Error: {str(e)}")
            result_queue.put((None, False))

    # def _compile_and_run_function(self, program, function_to_run, function_to_evolve, 
    #                         distances, numba_accelerate, result_queue):
    #     try:
    #         # Prepare namespace with required imports
    #         all_globals_namespace = {
    #             'np': np,
    #             'inf': float('inf')
    #         }
            
    #         # Execute the program
    #         exec(program, all_globals_namespace)
            
    #         # Get the functions
    #         run_func = all_globals_namespace[function_to_run]
    #         evolve_func = all_globals_namespace[function_to_evolve]

    #         try:
    #         # Try passing default parameters
    #             default_params = np.array([0.0, 0.0])  # Adjust as needed
    #             results = run_func(lambda r: evolve_func(r, default_params), distances)
    #         except TypeError:
    #             # Fallback to potential(r) if parameters aren't supported
    #             results = run_func(evolve_func, distances)
            
    #         # Handle both parameter styles
    #         # try:
    #         #     # Case 1: evaluate(potential_func, distances, epsilon, sigma)
    #         #     epsilon = 1.0  # Default value (can be overridden by inputs)
    #         #     sigma = 1.0    # Default value
    #         #     if isinstance(distances, tuple) and len(distances) == 3:
    #         #         # If inputs are packed as (distances, epsilon, sigma)
    #         #         distances, epsilon, sigma = distances
    #         #     results = run_func(evolve_func, distances, epsilon, sigma)
    #         # except TypeError:
    #         #     # Fallback: evaluate(potential_func, distances)
    #         #     results = run_func(evolve_func, distances)
            
    #         # Validate output type
    #         if not isinstance(results, (int, float)):
    #             if self._verbose:
    #                 print(f"❌ Invalid result type: {type(results)}")
    #             result_queue.put((None, False))
    #             return
                
    #         result_queue.put((results, True))
            
        except Exception as e:
            if self._verbose:
                import traceback
                print(f"💥 Execution failed:\n{traceback.format_exc()}")
            result_queue.put((None, False))
            
def _calls_ancestor(program: str, function_to_evolve: str) -> bool:
  """Returns whether the generated function is calling an earlier version."""
  for name in code_manipulation.get_functions_called(program):
    # In `program` passed into this function the most recently generated
    # function has already been renamed to `function_to_evolve` (wihout the
    # suffix). Therefore any function call starting with `function_to_evolve_v`
    # is a call to an ancestor function.
    if name.startswith(f'{function_to_evolve}_v'):
      return True
  return False


class Evaluator:
    """Class that analyses functions generated by LLMs."""

    def __init__(
        self,
        database: programs_database.ProgramsDatabase,
        template: code_manipulation.Program,
        function_to_evolve: str,
        function_to_run: str,
        inputs: Sequence[Any],
        timeout_seconds: int = 30,
        sandbox_class: Type[Sandbox] = PhysicsSandbox  # Make sandbox configurable
    ):
        self._database = database
        self._template = template
        self._function_to_evolve = function_to_evolve
        self._function_to_run = function_to_run
        self._inputs = inputs
        self._timeout_seconds = timeout_seconds
        self._sandbox = sandbox_class()  # Now uses passed class
        self._max_array_size = 1000

    def analyse(
        self,
        sample: str,
        island_id: int | None,
        version_generated: int | None,
        **kwargs  # Added for profiling support
    ) -> None:
        """Compiles the sample into a program and executes it on test inputs."""
        new_function, program = _sample_to_program(
            sample, version_generated, self._template, self._function_to_evolve)
        
        # print('new_function',new_function)
        # print('program',program)
        # assert 0 
        scores_per_test = {}
        evaluate_time = time.time()  # Start timing
        print(50*'-')
        for current_input in self._inputs:
            # print('current_input',current_input)
            test_output, runs_ok = self._sandbox.run(
                program=program,
                function_to_run=self._function_to_run,
                function_to_evolve=self._function_to_evolve,
                inputs=current_input,  # Changed order to match PhysicsSandbox
                timeout_seconds=self._timeout_seconds,
                **kwargs
            )
            # print('test_output',test_output) 
            print('program',program)
            print(runs_ok)
            # assert 0 
           
            
            if (runs_ok and not _calls_ancestor(program, self._function_to_evolve)
                and test_output is not None):
                if not isinstance(test_output, (int, float)):
                    raise ValueError('@function.run did not return an int/float score.')
                # Convert array to tuple for use as dictionary key
                scores_per_test[tuple(current_input)] = test_output
        
        evaluate_time = time.time() - evaluate_time  # Calculate duration
        if scores_per_test:
            self._database.register_program(
                new_function,
                island_id,
                scores_per_test,
                **kwargs,
                # evaluate_time=evaluate_time  # Pass timing info
            )
            
        