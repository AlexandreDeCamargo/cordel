"""FunSearch pipeline entry point."""
import argparse
import os
from collections.abc import Sequence
from typing import Any

import numpy as np

import code_manipulation
import config as config_lib
import evaluator as evaluator_lib
import logger as logger_lib
import programs_database
import sampler as sampler_lib


def _extract_function_names(specification: str) -> tuple[str, str]:
    """Returns (function_to_evolve, function_to_run) from the spec."""
    evolve = list(code_manipulation.yield_decorated(specification, 'funsearch', 'evolve'))
    if len(evolve) != 1:
        raise ValueError(
            f'Expected exactly 1 @funsearch.evolve decorated function, found {len(evolve)}.')
    run = list(code_manipulation.yield_decorated(specification, 'funsearch', 'run'))
    if len(run) != 1:
        raise ValueError(
            f'Expected exactly 1 @funsearch.run decorated function, found {len(run)}.')
    return evolve[0], run[0]


def main(
    specification: str,
    inputs: Sequence[Any],
    config: config_lib.Config,
    max_samples: int | None = None,
    target_score: float | None = None,
    backend: str = "ollama",
    llm_model: str = "codellama",
    llm_host: str = "http://localhost:11434",
    temperature: float = 0.8,
    max_tokens: int = 256,
    tensor_parallel_size: int = 1,
    reasoning_effort: str | None = None,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    save_dir: str | None = None,
) -> None:
    """Runs a FunSearch experiment."""
    function_to_evolve, function_to_run = _extract_function_names(specification)
    template = code_manipulation.text_to_program(specification)

    database = programs_database.ProgramsDatabase(
        config.programs_database, template, function_to_evolve)

    # Progress logger — prints every evaluation and optionally saves to disk.
    log = logger_lib.ProgressLogger(save_dir=save_dir)

    evaluators = [
        evaluator_lib.Evaluator(
            database=database,
            template=template,
            function_to_evolve=function_to_evolve,
            function_to_run=function_to_run,
            inputs=inputs,
            timeout_seconds=30,
            on_register=log.log,        # <-- hook the logger in here
        )
        for _ in range(config.num_evaluators)
    ]

    # Evaluate and register the seed implementation.
    print('Evaluating seed function...')
    initial_body = template.get_function(function_to_evolve).body
    evaluators[0].analyse(initial_body, island_id=None, version_generated=None)

    if backend == "vllm":
        llm = sampler_lib.VLLMLLMClass(
            samples_per_prompt=config.samples_per_prompt,
            model=llm_model,
            temperature=temperature,
            max_tokens=max_tokens,
            tensor_parallel_size=tensor_parallel_size,
            reasoning_effort=reasoning_effort,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
        )
    else:  # ollama (default)
        llm = sampler_lib.CodeLlamaLLM(
            samples_per_prompt=config.samples_per_prompt,
            model=llm_model,
            host=llm_host,
            temperature=temperature,
            num_predict=max_tokens,
        )

    samplers = [
        sampler_lib.Sampler(database, evaluators, llm, max_samples=max_samples)
        for _ in range(config.num_samplers)
    ]

    print(f'Starting evolutionary loop'
          f'{f" (max_samples={max_samples})" if max_samples else ""}'
          f'{f" (target_score={target_score})" if target_score is not None else ""}'
          f'...\n')

    for s in samplers:
        s.sample(target_score=target_score)

    print()
    database.print_top_functions()

    if save_dir:
        print(f'\nResults saved to: {os.path.abspath(save_dir)}/')
        print(f'  evaluations.jsonl  — full log (one JSON per line)')
        print(f'  best_functions.py  — top-{log._top_k} functions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FunSearch — symbolic regression via LLM')

    # --- problem ---
    parser.add_argument('--problem', choices=['lj', 'morse', 'ideal-gas'], default='morse',
                        help='Which problem to search for (default: morse)')

    # --- backend ---
    parser.add_argument('--backend', choices=['ollama', 'vllm'], default='ollama',
                        help='LLM backend (default: ollama)')
    parser.add_argument('--model', default=None,
                        help='Model name or local path. '
                             'Ollama default: codellama  |  vLLM: required')
    parser.add_argument('--host', default='http://localhost:11434',
                        help='Ollama server URL (ignored for vllm, default: http://localhost:11434)')
    parser.add_argument('--tensor-parallel-size', type=int, default=1,
                        help='Number of GPUs for vLLM tensor parallelism (default: 1)')
    parser.add_argument('--reasoning-effort', choices=['low', 'medium', 'high'], default=None,
                        help='Reasoning effort for reasoning models like GPT-OSS, DeepSeek-R1 (default: None)')
    parser.add_argument('--max-model-len', type=int, default=4096,
                        help='Max token context length for vLLM KV cache (default: 4096). '
                             'Lower = less GPU memory used.')
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.90,
                        help='Fraction of GPU memory vLLM may use (default: 0.90)')

    # --- sampling ---
    parser.add_argument('--temperature', type=float, default=0.8,
                        help='Sampling temperature (default: 0.8)')
    parser.add_argument('--max-tokens', type=int, default=256,
                        help='Max tokens per completion (default: 256)')

    # --- stopping ---
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Stop after N LLM calls (default: no limit)')
    parser.add_argument('--target-score', type=float, default=-1e-4,
                        help='Stop when best score >= this value (default: -1e-4)')

    # --- output ---
    parser.add_argument('--save-dir', default=None,
                        help='Directory for results (default: results_<problem>)')

    args = parser.parse_args()

    # defaults that depend on backend / problem
    if args.model is None:
        args.model = 'codellama' if args.backend == 'ollama' else None
    if args.model is None:
        parser.error('--model is required for the vllm backend')
    if args.save_dir is None:
        args.save_dir = f'results_{args.problem.replace("-", "_")}'

    kwargs = dict(
        max_samples=args.max_samples,
        target_score=args.target_score,
        backend=args.backend,
        llm_model=args.model,
        llm_host=args.host,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        tensor_parallel_size=args.tensor_parallel_size,
        reasoning_effort=args.reasoning_effort,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        save_dir=args.save_dir,
    )

    if args.problem == 'lj':
        run_lennard_jones(**kwargs)
    elif args.problem == 'morse':
        run_morse(**kwargs)
    elif args.problem == 'ideal-gas':
        run_ideal_gas(**kwargs)
    

