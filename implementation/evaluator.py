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

"""Physics-aware evaluator for Lennard-Jones potential optimization."""
import ast
from collections.abc import Sequence
import copy
import numpy as np
import pickle
import tempfile
import time
from typing import Any, Dict, Optional, Tuple

import code_manipulation
import programs_database


class PhysicsSandbox:
    """Secure environment for evaluating generated potentials."""
    
    def __init__(self, reference_data: Dict[str, np.ndarray]):
        """
        Args:
            reference_data: Contains:
                'r_values': Array of interatomic distances
                'energy': Reference energy values
                'virial': Reference virial values
                'temperature' (optional): Temperature values
        """
        self.reference_data = reference_data
        self._allowed_modules = {'numpy': np}
        
    def _safe_execute(self, code: str) -> Optional[Dict[str, Any]]:
        """Executes code in a restricted environment."""
        # Create limited globals
        restricted_globals = {
            '__builtins__': {
                'range': range,
                'float': float,
                'int': int,
                'bool': bool,
                'enumerate': enumerate,
                'zip': zip,
            },
            **self._allowed_modules
        }
        local_vars = {}
        
        try:
            # Validate AST first
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    if not any(alias.name in self._allowed_modules 
                             for alias in node.names):
                        return None
                        
            # Execute in temporary namespace
            exec(code, restricted_globals, local_vars)
            return local_vars
        except:
            return None
            
    def run(
        self,
        program: str,
        function_to_run: str,
        test_input: str,  # Unused, kept for interface
        timeout_seconds: int = 30
    ) -> Tuple[Optional[Dict[str, float]], bool]:
        """Evaluates potential against reference data."""
        start_time = time.time()
        result = None
        
        try:
            # Parse and validate program
            local_vars = self._safe_execute(program)
            if local_vars is None:
                return None, False
                
            # Get the potential function
            potential_func = local_vars.get('lj_potential')
            if not callable(potential_func):
                return None, False
                
            # Calculate predictions
            r = self.reference_data['r_values']
            energy_pred = np.array([potential_func(ri) for ri in r])
            
            # Calculate virial (pressure) via finite differences
            h = 1e-5
            virial_pred = -r * np.array([
                (potential_func(ri + h) - potential_func(ri - h))/(2*h)
                for ri in r
            ])
            
            # Calculate errors
            energy_error = np.mean((energy_pred - self.reference_data['energy'])**2)
            virial_error = np.mean((virial_pred - self.reference_data['virial'])**2)
            
            # Optional temperature-dependent evaluation
            if 'temperature' in self.reference_data:
                temp = self.reference_data['temperature']
                temp_error = np.mean((
                    potential_func(r) * temp - 
                    self.reference_data['energy'] * temp
                )**2)
                result = {
                    'energy_error': float(energy_error),
                    'virial_error': float(virial_error),
                    'temperature_error': float(temp_error)
                }
            else:
                result = {
                    'energy_error': float(energy_error),
                    'virial_error': float(virial_error)
                }
                
            return result, True
            
        except Exception as e:
            return None, False
        finally:
            # Enforce timeout
            if time.time() - start_time > timeout_seconds:
                return None, False


class PhysicsEvaluator:
    """Evaluator for Lennard-Jones potential optimization."""
    
    def __init__(
        self,
        database: programs_database.ProgramsDatabase,
        template: code_manipulation.Program,
        function_to_evolve: str = 'lj_potential',
        function_to_run: str = 'evaluate_potential',
        reference_data: Optional[Dict[str, np.ndarray]] = None,
        timeout_seconds: int = 30,
        weights: Dict[str, float] = {'energy': 0.7, 'virial': 0.3}
    ):
        """
        Args:
            database: Programs database to register results
            template: Base program template
            function_to_evolve: Name of function being optimized
            function_to_run: Name of evaluation function
            reference_data: Reference simulation/experimental data
            timeout_seconds: Maximum execution time
            weights: Scoring weights for different metrics
        """
        self._database = database
        self._template = template
        self._function_to_evolve = function_to_evolve
        self._function_to_run = function_to_run
        self._timeout_seconds = timeout_seconds
        self._weights = weights
        
        if reference_data is None:
            raise ValueError("Reference data must be provided")
        self._sandbox = PhysicsSandbox(reference_data)
        
    def _trim_function_body(self, generated_code: str) -> str:
        """Extracts just the function body from generated code."""
        if not generated_code:
            return ''
            
        code = f'def fake_header():\n{generated_code}'
        tree = None
        while tree is None:
            try:
                tree = ast.parse(code)
            except SyntaxError as e:
                code = '\n'.join(code.splitlines()[:e.lineno - 1])
                
        if not code:
            return ''
            
        class FunctionVisitor(ast.NodeVisitor):
            def __init__(self):
                self.end_line = None
                
            def visit_FunctionDef(self, node):
                if node.name == 'fake_header':
                    self.end_line = node.end_lineno
                    
        visitor = FunctionVisitor()
        visitor.visit(tree)
        return '\n'.join(code.splitlines()[1:visitor.end_line]) + '\n\n'
        
    def _sample_to_program(
        self,
        generated_code: str,
        version_generated: Optional[int]
    ) -> Tuple[code_manipulation.Function, str]:
        """Converts generated code to executable program."""
        body = self._trim_function_body(generated_code)
        
        if version_generated is not None:
            body = code_manipulation.rename_function_calls(
                body,
                f'{self._function_to_evolve}_v{version_generated}',
                self._function_to_evolve)
                
        program = copy.deepcopy(self._template)
        evolved_function = program.get_function(self._function_to_evolve)
        evolved_function.body = body
        return evolved_function, str(program)
        
    def _calls_ancestor(self, program: str) -> bool:
        """Checks if program calls previous versions."""
        for name in code_manipulation.get_functions_called(program):
            if name.startswith(f'{self._function_to_evolve}_v'):
                return True
        return False
        
    def analyse(
        self,
        sample: str,
        island_id: Optional[int],
        version_generated: Optional[int],
    ) -> None:
        """Evaluates and registers a generated potential."""
        new_function, program = self._sample_to_program(
            sample, version_generated)
            
        # Skip if calls ancestor functions
        if self._calls_ancestor(program):
            return
            
        # Execute in sandbox
        scores, runs_ok = self._sandbox.run(
            program, 
            self._function_to_run,
            'unused_input',
            self._timeout_seconds
        )
        
        # Register if successful
        if runs_ok and scores:
            self._database.register_program(
                new_function, 
                island_id, 
                scores
            )