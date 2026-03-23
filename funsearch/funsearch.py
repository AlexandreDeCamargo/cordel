"""FunSearch pipeline entry point."""
import argparse
import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from funsearch import code_manipulation
from funsearch import config as config_lib
from funsearch import evaluator as evaluator_lib
from funsearch import logger as logger_lib
from funsearch import programs_database
from funsearch import sampler as sampler_lib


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
    timeout_seconds: int = 30,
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
            timeout_seconds=timeout_seconds,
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


def precompute_h2_reference(
    bond_lengths_ang: list[float] | None = None,
    basis: str = '6-31g',
    grid_level: int = 3,
) -> dict:
    """Precompute H2 reference data for XC functional discovery.

    Runs once before FunSearch starts.  Returns a dict with:
      bond_lengths  – H-H distances used (Å)
      e_ref         – FCI total energies (Ha) — honest scoring target
      rho_ref       – electron density on LDA quadrature grid per geometry
      w_ref         – quadrature weights per geometry
      exc_ref       – LDA XC energy density per geometry  (cheap param fitting)
    """
    from pyscf import cc, dft, fci, gto, scf
    from pyscf.dft import numint as dft_numint

    if bond_lengths_ang is None:
        # Training range: 0.5 – 3.5 Å  (15 points)
        bond_lengths_ang = np.linspace(0.5, 3.5, 15).tolist()

    print(f'Precomputing H2 reference data at {len(bond_lengths_ang)} geometries '
          f'({basis}, FCI)...')

    e_ref, rho_ref, w_ref, exc_ref = [], [], [], []

    for R in bond_lengths_ang:
        mol = gto.M(
            atom=f'H 0 0 0; H 0 0 {R}',
            basis=basis,
            unit='Angstrom',
            verbose=0,
            output='/dev/null',
        )

        # --- FCI reference energy ---
        mf_hf = scf.RHF(mol)
        mf_hf.verbose = 0
        mf_hf.kernel()
        ci       = fci.FCI(mol, mf_hf.mo_coeff)
        ci.verbose = 0
        e_fci, _ = ci.kernel()
        e_ref.append(float(e_fci))

        # --- LDA density + XC for cheap grid fitting in evaluate() ---
        mf_lda           = dft.RKS(mol)
        mf_lda.xc        = 'lda,vwn'
        mf_lda.grids.level = grid_level
        mf_lda.verbose   = 0
        mf_lda.kernel()

        dm      = mf_lda.make_rdm1()
        grids   = mf_lda.grids
        ao_vals = dft_numint.eval_ao(mol, grids.coords)
        rho     = dft_numint.eval_rho(mol, ao_vals, dm)

        exc_lda, _, _, _ = dft.libxc.eval_xc('lda,vwn', rho)

        rho_ref.append(rho)
        w_ref.append(np.asarray(grids.weights, dtype=float))
        exc_ref.append(np.asarray(exc_lda,     dtype=float))

        print(f'  R={R:.3f} Å  →  E_FCI={e_fci:.6f} Ha')

    return {
        'bond_lengths': bond_lengths_ang,
        'e_ref':        e_ref,
        'rho_ref':      rho_ref,
        'w_ref':        w_ref,
        'exc_ref':      exc_ref,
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
    # H2 geometry range — split into train + OOD.
    # Keep small: each evaluate() runs (n_train + n_ood) full PySCF SCF cycles.
    # Rule of thumb: ~3s/geometry → 8+4=12 geometries ≈ 36s + overhead.
    train_range: tuple[float, float] = (0.5, 2.0),
    ood_range:   tuple[float, float] = (2.0, 3.0),
    n_train: int = 8,
    n_ood:   int = 4,
    basis: str = '6-31g',
) -> None:
    """Run FunSearch to discover an XC functional on H2 dissociation data."""
    if spec_path is None:
        spec_path = os.path.join(os.path.dirname(__file__), 'xc_spec.py')

    with open(spec_path) as f:
        specification = f.read()

    # Pre-compute reference data (runs once, outside the FunSearch loop)
    train_lengths = np.linspace(*train_range, n_train).tolist()
    ood_lengths   = np.linspace(*ood_range,   n_ood).tolist()

    data_train = precompute_h2_reference(train_lengths, basis=basis)
    data_ood   = precompute_h2_reference(ood_lengths,   basis=basis)

    # Each element of inputs is one test case.
    # Passing dicts inside single-element tuples so the sandbox unpacks them
    # correctly via run_func(evolve_func, data_dict) without any clipping.
    inputs = [
        (data_train,),   # in-distribution
        (data_ood,),     # OOD — extrapolation to larger bond lengths
    ]
    config = config_lib.Config()

    # PySCF SCF per geometry is expensive — each evaluate() call runs
    # n_train + n_ood SCF calculations.  Increase timeout accordingly.
    # Rule of thumb: ~3s per geometry + 5s overhead.
    scf_timeout = int((n_train + n_ood) * 3 + 10)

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
