"""FunSearch pipeline entry point — GGA XC functional discovery."""
import argparse
import dataclasses
import json
import os
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np

from funsearch import code_manipulation
from funsearch import config as config_lib
from funsearch import evaluator as evaluator_lib
from funsearch import logger as logger_lib
from funsearch import programs_database
from funsearch import sampler as sampler_lib
from funsearch.xc_seeds import XC_SEEDS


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


def _save_run_config(save_dir: str, stamp: str, **kwargs) -> str:
    """Save run configuration as a timestamped JSON file."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f'run_config_{stamp}.json')
    with open(path, 'w') as f:
        json.dump(kwargs, f, indent=2, default=str)
    print(f'Run config saved to: {path}')
    return path


def main(
    specification: str,
    inputs: Sequence[Any],
    config: config_lib.Config,
    max_samples: int | None = None,
    target_score: float | None = None,
    backend: str = "ollama",
    llm_model: str = "codellama",
    llm_host: str = "http://localhost:11434",
    temperature: float = 0.7,
    max_tokens: int = 256,
    tensor_parallel_size: int = 1,
    reasoning_effort: str | None = None,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    save_dir: str | None = None,
    timeout_seconds: int = 30,
) -> None:
    """Runs a FunSearch experiment."""
    function_to_evolve, function_to_run = _extract_function_names(specification)
    template = code_manipulation.text_to_program(specification)

    database = programs_database.ProgramsDatabase(
        config.programs_database, template, function_to_evolve)

    run_config = {
        'started': datetime.now().isoformat(),
        'backend': backend,
        'llm_model': llm_model,
        'llm_host': llm_host,
        'temperature': temperature,
        'max_tokens': max_tokens,
        'max_samples': max_samples,
        'target_score': target_score,
        'timeout_seconds': timeout_seconds,
        'tensor_parallel_size': tensor_parallel_size,
        'reasoning_effort': reasoning_effort,
        'max_model_len': max_model_len,
        'gpu_memory_utilization': gpu_memory_utilization,
        'num_evaluators': config.num_evaluators,
        'num_samplers': config.num_samplers,
        'samples_per_prompt': config.samples_per_prompt,
        'num_islands': config.programs_database.num_islands,
    }
    log = logger_lib.ProgressLogger(save_dir=save_dir, run_config=run_config)

    evaluators = [
        evaluator_lib.Evaluator(
            database=database,
            template=template,
            function_to_evolve=function_to_evolve,
            function_to_run=function_to_run,
            inputs=inputs,
            timeout_seconds=timeout_seconds,
            on_register=log.log,
        )
        for _ in range(config.num_evaluators)
    ]

    if save_dir:
        _save_run_config(
            save_dir,
            stamp=log._stamp,
            timestamp=datetime.now().isoformat(),
            backend=backend,
            model=llm_model,
            temperature=temperature,
            max_tokens=max_tokens,
            max_samples=max_samples,
            target_score=target_score,
            tensor_parallel_size=tensor_parallel_size,
            reasoning_effort=reasoning_effort,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            timeout_seconds=timeout_seconds,
            config=dataclasses.asdict(config),
        )

    # Evaluate and register seed implementations.
    print('Evaluating seed functions...')
    initial_body = template.get_function(function_to_evolve).body
    evaluators[0].analyse(initial_body, island_id=None, version_generated=None)

    for seed_body in XC_SEEDS:
        print(f'  Seeding: {seed_body.strip().splitlines()[0]}...')
        evaluators[0].analyse(seed_body, island_id=None, version_generated=None)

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
        print(f'  run_config_{log._stamp}.json  — run configuration')
        print(f'  evaluations_{log._stamp}.jsonl  — full log')
        print(f'  best_functions_{log._stamp}.py  — top-{log._top_k} functions')


def precompute_h2_reference(
    bond_lengths_ang: list[float] | None = None,
    basis: str = '6-31g',
    grid_level: int = 3,
) -> dict:
    """Precompute H2 FCI reference energies and densities.

    Runs once before FunSearch starts.  Returns a dict with:
      bond_lengths  – H-H distances used (Å)
      e_ref         – FCI total energies (Ha)
      rho_ref       – FCI electron density on DFT quadrature grid per geometry
      w_ref         – quadrature weights per geometry
      basis         – basis set string
    """
    from pyscf import dft, fci, gto, scf
    from pyscf.dft import numint as dft_numint

    if bond_lengths_ang is None:
        bond_lengths_ang = np.linspace(0.5, 3.5, 15).tolist()

    print(f'Precomputing H2 FCI reference at {len(bond_lengths_ang)} geometries '
          f'({basis}, energy+density)...')

    e_ref, rho_ref, w_ref = [], [], []

    for R in bond_lengths_ang:
        mol = gto.M(
            atom=f'H 0 0 0; H 0 0 {R}',
            basis=basis,
            unit='Angstrom',
            verbose=0,
            output='/dev/null',
        )

        mf_hf = scf.RHF(mol)
        mf_hf.verbose = 0
        mf_hf.kernel()

        ci = fci.FCI(mol, mf_hf.mo_coeff)
        ci.verbose = 0
        e_fci, civec = ci.kernel()
        e_ref.append(float(e_fci))

        norb    = mf_hf.mo_coeff.shape[1]
        nelec   = mol.nelec
        rdm1_mo = fci.direct_spin0.make_rdm1(civec, norb, nelec)
        rdm1_ao = mf_hf.mo_coeff @ rdm1_mo @ mf_hf.mo_coeff.T

        grids = dft.gen_grid.Grids(mol)
        grids.level = grid_level
        grids.build()

        ao_vals = dft_numint.eval_ao(mol, grids.coords)
        rho_fci = dft_numint.eval_rho(mol, ao_vals, rdm1_ao)

        rho_ref.append(rho_fci)
        w_ref.append(np.asarray(grids.weights, dtype=float))

        print(f'  R={R:.3f} Å  →  E_FCI={e_fci:.6f} Ha')

    return {
        'bond_lengths': bond_lengths_ang,
        'e_ref':        e_ref,
        'rho_ref':      rho_ref,
        'w_ref':        w_ref,
        'basis':        basis,
    }


def run_xc(
    max_samples: int | None = None,
    target_score: float = -1e-3,
    backend: str = 'ollama',
    llm_model: str = 'codellama',
    llm_host: str = 'http://localhost:11434',
    temperature: float = 0.7,
    max_tokens: int = 256,
    tensor_parallel_size: int = 1,
    reasoning_effort: str | None = None,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    save_dir: str | None = 'results_xc',
    geom_range: tuple[float, float] = (0.5, 3.0),
    n_geom: int = 50,
    basis: str = '6-31g',
    timeout_seconds: int | None = None,
) -> None:
    """Run FunSearch to discover a GGA XC functional on H2 dissociation data."""
    spec_path = os.path.join(os.path.dirname(__file__), 'xc_spec_jax.py')
    with open(spec_path) as f:
        specification = f.read()

    bond_lengths = np.linspace(*geom_range, n_geom).tolist()
    data = precompute_h2_reference(bond_lengths, basis=basis)
    inputs = [(data,)]
    config = config_lib.Config()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, 'xc_settings.json'), 'w') as f:
            json.dump({
                'geom_range': list(geom_range),
                'n_geom': n_geom,
                'basis': basis,
                'bond_lengths': bond_lengths,
            }, f, indent=2)

    scf_timeout = timeout_seconds if timeout_seconds is not None else max(n_geom * 6 + 60, 120)

    main(
        specification=specification,
        inputs=inputs,
        config=config,
        max_samples=max_samples,
        target_score=target_score,
        backend=backend,
        llm_model=llm_model,
        llm_host=llm_host,
        temperature=temperature,
        max_tokens=max_tokens,
        tensor_parallel_size=tensor_parallel_size,
        reasoning_effort=reasoning_effort,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        save_dir=save_dir,
        timeout_seconds=scf_timeout,
    )


def cli() -> None:
    """Console-script entry point."""
    parser = argparse.ArgumentParser(
        description='FunSearch — GGA XC functional discovery via LLM-guided evolution')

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
                        help='Reasoning effort for reasoning models (default: None)')
    parser.add_argument('--max-model-len', type=int, default=4096,
                        help='Max token context length for vLLM KV cache (default: 4096)')
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.90,
                        help='Fraction of GPU memory vLLM may use (default: 0.90)')

    # --- sampling ---
    parser.add_argument('--temperature', type=float, default=0.7,
                        help='Sampling temperature (default: 0.7)')
    parser.add_argument('--max-tokens', type=int, default=256,
                        help='Max tokens per completion (default: 256)')

    # --- stopping ---
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Stop after N accepted LLM samples (default: no limit)')
    parser.add_argument('--target-score', type=float, default=-1e-2,
                        help='Stop when best score >= this value (default: -1e-2)')

    # --- geometry / timeout ---
    parser.add_argument('--n-geom', type=int, default=50,
                        help='Number of H2 geometries (default: 50). '
                             'Use fewer (e.g. 15) on slow nodes to avoid timeouts.')
    parser.add_argument('--timeout', type=int, default=None,
                        help='Per-evaluation timeout in seconds (default: n_geom * 6 + 60)')

    # --- output ---
    parser.add_argument('--save-dir', default='results_xc',
                        help='Directory for results (default: results_xc)')

    args = parser.parse_args()

    if args.model is None:
        args.model = 'codellama' if args.backend == 'ollama' else None
    if args.model is None:
        parser.error('--model is required for the vllm backend')

    run_xc(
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
        n_geom=args.n_geom,
        timeout_seconds=args.timeout,
    )


if __name__ == '__main__':
    cli()
