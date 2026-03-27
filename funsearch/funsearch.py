"""FunSearch pipeline entry point."""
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


# ---------------------------------------------------------------------------
# Known XC functional forms — seeded into the ProgramsDatabase so the LLM
# has real physics to build on from the start.
# Each entry is the BODY of  xc_energy(rho, params) -> np.ndarray
# ---------------------------------------------------------------------------
_XC_SEEDS = [
    # Dirac-Slater exchange (exact for uniform electron gas)
    """\
    Cx = 0.7385587663820223
    return -Cx * rho ** (1.0 / 3.0)
""",
    # Full LDA: Dirac exchange + VWN5 correlation
    """\
    rho_safe = np.maximum(rho, 1e-30)
    exchange = -0.7385587663820223 * rho_safe ** (1.0 / 3.0)
    rs = (3.0 / (4.0 * np.pi * rho_safe)) ** (1.0 / 3.0)
    x = np.sqrt(rs)
    A, x0, b, c = 0.0310907, -0.10498, 3.72744, 12.9352
    Q = np.sqrt(4 * c - b * b)
    X = x * x + b * x + c
    X0 = x0 * x0 + b * x0 + c
    ec = A * (np.log(x * x / X)
              + 2 * b / Q * np.arctan(Q / (2 * x + b))
              - b * x0 / X0 * (np.log((x - x0) ** 2 / X)
                                + 2 * (b + 2 * x0) / Q * np.arctan(Q / (2 * x + b))))
    return exchange + ec
""",
    # Dirac exchange + Gunnarsson-Lundqvist correlation
    """\
    rho_safe = np.maximum(rho, 1e-30)
    exchange = -0.7385587663820223 * rho_safe ** (1.0 / 3.0)
    rs = (3.0 / (4.0 * np.pi * rho_safe)) ** (1.0 / 3.0)
    x = rs / 11.4
    ec = -0.0333 * ((1 + x ** 3) * np.log(1 + 1.0 / x) + x / 2 - x ** 2 - 1.0 / 3.0)
    return exchange + ec
""",
    # Xalpha exchange (alpha from params[0])
    """\
    alpha = np.abs(params[0]) + 0.5
    return -1.5 * alpha * (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) * rho ** (1.0 / 3.0)
""",
    # VWN correlation only (no exchange)
    """\
    rho_safe = np.maximum(rho, 1e-30)
    rs = (3.0 / (4.0 * np.pi * rho_safe)) ** (1.0 / 3.0)
    x = np.sqrt(rs)
    A, x0, b, c = 0.0310907, -0.10498, 3.72744, 12.9352
    Q = np.sqrt(4 * c - b * b)
    X = x * x + b * x + c
    X0 = x0 * x0 + b * x0 + c
    ec = A * (np.log(x * x / X)
              + 2 * b / Q * np.arctan(Q / (2 * x + b))
              - b * x0 / X0 * (np.log((x - x0) ** 2 / X)
                                + 2 * (b + 2 * x0) / Q * np.arctan(Q / (2 * x + b))))
    return ec
""",
]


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
    temperature: float = 0.8,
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

    # Progress logger — prints every evaluation and optionally saves to disk.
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
            on_register=log.log,        # <-- hook the logger in here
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

    for seed_body in _XC_SEEDS:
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
          f'({basis})...')

    e_ref, rho_ref, w_ref = [], [], []

    for R in bond_lengths_ang:
        mol = gto.M(
            atom=f'H 0 0 0; H 0 0 {R}',
            basis=basis,
            unit='Angstrom',
            verbose=0,
            output='/dev/null',
        )

        # --- FCI energy + FCI 1-RDM ---
        mf_hf = scf.RHF(mol)
        mf_hf.verbose = 0
        mf_hf.kernel()

        ci       = fci.FCI(mol, mf_hf.mo_coeff)
        ci.verbose = 0
        e_fci, civec = ci.kernel()
        e_ref.append(float(e_fci))

        # FCI 1-RDM in MO basis → AO basis
        norb  = mf_hf.mo_coeff.shape[1]
        nelec = mol.nelec
        rdm1_mo = fci.direct_spin0.make_rdm1(civec, norb, nelec)
        rdm1_ao = mf_hf.mo_coeff @ rdm1_mo @ mf_hf.mo_coeff.T

        # Evaluate FCI density on a DFT quadrature grid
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
    spec_path: str | None = None,
    max_samples: int | None = None,
    target_score: float = -1e-3,
    backend: str = 'ollama',
    llm_model: str = 'codellama',
    llm_host: str = 'http://localhost:11434',
    temperature: float = 1.0,
    max_tokens: int = 256,
    tensor_parallel_size: int = 1,
    reasoning_effort: str | None = None,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    save_dir: str | None = 'results_xc',
    geom_range: tuple[float, float] = (0.5, 3.0),
    n_geom: int = 50,
    basis: str = '6-31g',
) -> None:
    """Run FunSearch to discover an XC functional on H2 dissociation data."""
    if spec_path is None:
        spec_path = os.path.join(os.path.dirname(__file__), 'xc_spec.py')

    with open(spec_path) as f:
        specification = f.read()

    # Pre-compute reference data (runs once, outside the FunSearch loop)
    bond_lengths = np.linspace(*geom_range, n_geom).tolist()
    data = precompute_h2_reference(bond_lengths, basis=basis)
    inputs = [(data,)]
    config = config_lib.Config()

    # Save XC-specific settings alongside the main config
    if save_dir:
        xc_config_path = os.path.join(save_dir, 'xc_settings.json')
        os.makedirs(save_dir, exist_ok=True)
        with open(xc_config_path, 'w') as f:
            json.dump({
                'geom_range': list(geom_range),
                'n_geom': n_geom,
                'basis': basis,
                'bond_lengths': bond_lengths,
            }, f, indent=2)

    scf_timeout = 6 * 3600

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
    """Console-script entry point (also called by ``if __name__ == '__main__'``)."""
    parser = argparse.ArgumentParser(description='FunSearch — symbolic regression via LLM')

    # --- problem ---
    parser.add_argument('--problem', choices=['xc'], default='xc',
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
    parser.add_argument('--target-score', type=float, default=-1e-2,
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
    if args.problem == 'xc':
        run_xc(**kwargs)


if __name__ == '__main__':
    cli()
