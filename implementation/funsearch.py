"""Physics-optimized FunSearch pipeline for Lennard-Jones potential discovery."""
from collections.abc import Sequence
from typing import Any

import code_manipulation
import config as config_lib
import evaluator
import programs_database
import sampler


def _extract_function_names(specification: str) -> tuple[str, str]:
    """Returns the names of the potential function and evaluation function."""
    # Find function decorated with @physics.evolve (potential to optimize)
    evolve_functions = list(
        code_manipulation.yield_decorated(specification, 'physics', 'evolve'))
    if len(evolve_functions) != 1:
        raise ValueError('Expected 1 function decorated with `@physics.evolve`.')
    
    # Find function decorated with @physics.run (evaluation function)
    run_functions = list(
        code_manipulation.yield_decorated(specification, 'physics', 'run'))
    if len(run_functions) != 1:
        raise ValueError('Expected 1 function decorated with `@physics.run`.')
    
    return evolve_functions[0], run_functions[0]


def main(
    specification: str,
    reference_data: dict[str, Any],  # Changed from generic inputs to physics data
    config: config_lib.Config,
    use_physics_constraints: bool = True
) -> None:
    """Launches physics-optimized FunSearch experiment for LJ potentials.
    
    Args:
        specification: Code containing the potential function template
        reference_data: Dictionary containing:
            - 'r_values': Array of interatomic distances
            - 'energy': Reference energy values
            - 'virial': Reference virial values
        config: Experiment configuration
        use_physics_constraints: Whether to enable physics-aware sampling
    """
    function_to_evolve, function_to_run = _extract_function_names(specification)

    template = code_manipulation.text_to_program(specification)
    database = programs_database.ProgramsDatabase(
        config.programs_database, template, function_to_evolve)

    # Create physics-aware evaluators
    evaluators = []
    for _ in range(config.num_evaluators):
        evaluators.append(evaluator.PhysicsEvaluator(
            database=database,
            template=template,
            function_to_evolve=function_to_evolve,
            function_to_run=function_to_run,
            reference_data=reference_data,  # Physics-specific data
            timeout_seconds=config.timeout_seconds
        ))

    # Register initial implementation
    initial_function = template.get_function(function_to_evolve)
    evaluators[0].analyse(
        initial_function.body,
        island_id=None,
        version_generated=None
    )

    # Create samplers (with optional physics constraints)
    samplers = []
    for _ in range(config.num_samplers):
        samplers.append(sampler.Sampler(
            database=database,
            evaluators=evaluators,
            samples_per_prompt=config.samples_per_prompt,
            use_physics_constraints=use_physics_constraints
        ))

    # Start sampling (can be parallelized)
    for s in samplers:
        s.sample()