"""CORDEL pipeline entry point — 2-RDM cumulant functional discovery."""
import argparse
import dataclasses
import json
import os
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np

from cordel import code_manipulation
from cordel import config as config_lib
from cordel import evaluator as evaluator_lib
from cordel import logger as logger_lib
from cordel import nof_data
from cordel import nof_scf
from cordel import programs_database
from cordel import sampler as sampler_lib


def _extract_function_names(specification: str) -> tuple[str, str]:
    """Returns (function_to_evolve, function_to_run) from the spec."""
    evolve = list(code_manipulation.yield_decorated(specification, 'cordel', 'evolve'))
    if len(evolve) != 1:
        raise ValueError(
            f'Expected exactly 1 @cordel.evolve decorated function, found {len(evolve)}.')
    run = list(code_manipulation.yield_decorated(specification, 'cordel', 'run'))
    if len(run) != 1:
        raise ValueError(
            f'Expected exactly 1 @cordel.run decorated function, found {len(run)}.')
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
    top_p: float = 0.8,
    top_k: int = 20,
    dtype: str = 'bfloat16',
    enforce_eager: bool = True,
    expert_parallel: bool = False,
    kv_cache_dtype: str | None = None,
    save_dir: str | None = None,
    timeout_seconds: int = 30,
    seeds: Sequence[str] | None = None,
    prompt_docstring: str | None = None,
    system_prompt: str | None = None,
) -> None:
    """Runs a CORDEL search."""
    if seeds is None:
        seeds = ()
    function_to_evolve, function_to_run = _extract_function_names(specification)
    template = code_manipulation.text_to_program(specification)

    database = programs_database.ProgramsDatabase(
        config.programs_database, template, function_to_evolve,
        prompt_docstring=prompt_docstring or programs_database.DEFAULT_PROMPT_DOCSTRING)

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
        'top_p': top_p,
        'top_k': top_k,
        'dtype': dtype,
        'enforce_eager': enforce_eager,
        'expert_parallel': expert_parallel,
        'kv_cache_dtype': kv_cache_dtype,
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
        os.environ['CORDEL_SAVE_DIR'] = save_dir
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
            top_p=top_p,
            top_k=top_k,
            dtype=dtype,
            enforce_eager=enforce_eager,
            expert_parallel=expert_parallel,
            kv_cache_dtype=kv_cache_dtype,
            timeout_seconds=timeout_seconds,
            config=dataclasses.asdict(config),
        )

    # Evaluate and register seed implementations.
    print('Evaluating seed functions...')
    initial_body = template.get_function(function_to_evolve).body
    evaluators[0].analyse(initial_body, island_id=None, version_generated=None)

    for seed_body in seeds:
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
            top_p=top_p,
            top_k=top_k,
            dtype=dtype,
            enforce_eager=enforce_eager,
            expert_parallel=expert_parallel,
            kv_cache_dtype=kv_cache_dtype,
            system_prompt=system_prompt,
        )
    elif backend == "claude":
        llm = sampler_lib.ClaudeLLM(
            samples_per_prompt=config.samples_per_prompt,
            model=llm_model,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            system_prompt=system_prompt,
        )
    else:  # ollama (default)
        llm = sampler_lib.CodeLlamaLLM(
            samples_per_prompt=config.samples_per_prompt,
            model=llm_model,
            host=llm_host,
            temperature=temperature,
            num_predict=max_tokens,
            system_prompt=system_prompt,
            timeout=timeout_seconds,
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


BASIS_SIZE_PER_ELECTRON = 120
BASIS_SIZE_MIN = 200
POTENTIAL_QUADRATURE = 20001
EDGE_OFFSET = 1e-9
WELL_DEPTH_SCALE = 240.0
WELL_DEPTH_SPREAD = 7.0 / 6.0


def _sine_hamiltonian(a, b, c, n_basis, n_quad):
    xq = np.linspace(0.0, 1.0, n_quad)
    vq = -np.sum(a[:, None] * np.exp(-(xq[None, :] - b[:, None]) ** 2
                                     / (2.0 * c[:, None] ** 2)), axis=0)
    m = np.arange(0, 2 * n_basis + 1)
    amp = np.trapezoid(np.cos(np.pi * m[:, None] * xq[None, :]) * vq[None, :],
                       xq, axis=1)
    k = np.arange(1, n_basis + 1)
    v_mat = amp[np.abs(k[:, None] - k[None, :])] - amp[k[:, None] + k[None, :]]
    return np.diag(0.5 * (k * np.pi) ** 2) + v_mat, k


def _density_derivatives(coeff, kvec, x):
    import jax
    import jax.numpy as jnp

    def dens(xx):
        psi = jnp.sqrt(2.0) * jnp.sin(kvec * jnp.pi * xx)
        return jnp.sum((coeff.T @ psi) ** 2)

    d1 = jax.grad(dens)
    d2 = jax.grad(d1)
    return (np.asarray(jax.vmap(dens)(x)),
            np.asarray(jax.vmap(d1)(x)),
            np.asarray(jax.vmap(d2)(x)))


def precompute_ke_1d_reference(
    n_electrons: int = 1,
    n_potentials: int = 100,
    n_grid: int = 500,
    seed: int = 0,
    n_test: int = 0,
) -> dict:
    """Precompute exact 1D box densities and kinetic energies."""
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)

    n_basis = max(BASIS_SIZE_MIN, BASIS_SIZE_PER_ELECTRON * n_electrons)
    depth_lo = WELL_DEPTH_SCALE * n_electrons ** 2
    depth_hi = depth_lo * WELL_DEPTH_SPREAD
    rng = np.random.default_rng(seed)
    x = np.linspace(EDGE_OFFSET, 1.0 - EDGE_OFFSET, n_grid)
    dx = float(x[1] - x[0])
    xj = jnp.asarray(x)

    densities, grads, laps, t_ref, potentials = [], [], [], [], []

    print(f'Precomputing {n_potentials + n_test} 1D references '
          f'({n_potentials} train, {n_test} test, N={n_electrons}, '
          f'grid={n_grid}, sine basis={n_basis}, '
          f'well depth [{depth_lo:.0f}, {depth_hi:.0f}])...')

    for _ in range(n_potentials + n_test):
        a = rng.uniform(depth_lo, depth_hi, size=3)
        b = rng.uniform(0.4, 0.6, size=3)
        c = rng.uniform(0.03, 0.1, size=3)

        ham, k = _sine_hamiltonian(a, b, c, n_basis, POTENTIAL_QUADRATURE)
        _, vecs = np.linalg.eigh(ham)
        coeff = vecs[:, :n_electrons]

        n, dn, d2n = _density_derivatives(
            jnp.asarray(coeff), jnp.asarray(k, dtype=jnp.float64), xj)

        potentials.append(-np.sum(
            a[:, None] * np.exp(-(x[None, :] - b[:, None]) ** 2
                                / (2.0 * c[:, None] ** 2)), axis=0))
        densities.append(n)
        grads.append(dn)
        laps.append(d2n)
        t_ref.append(0.5 * float(np.sum((coeff ** 2)
                                        * ((k[:, None] * np.pi) ** 2))))

    print(f'  mean exact T = {np.mean(t_ref[n_test:]):.6f} Ha')

    out = {
        'densities': densities[n_test:],
        'grads': grads[n_test:],
        'laps': laps[n_test:],
        'potentials': potentials[n_test:],
        'x': x,
        'T_ref': t_ref[n_test:],
        'dx': dx,
        'n_electrons': n_electrons,
        'n_grid': n_grid,
    }
    if n_test:
        out['test'] = {
            'densities': densities[:n_test],
            'grads': grads[:n_test],
            'laps': laps[:n_test],
            'T_ref': t_ref[:n_test],
        }
    return out


KE_SEEDS_1D = [
    """\
    return params[0] * a ** 3
""",
]

KE_UNC_SEEDS_1D = [
    """\
    return params[0] * a
""",
]

KE_PROMPT_DOCSTRING_1D = (
    'Vectorized array function of arrays a, b, c; return an array of the same shape. '
    'Scored by an error metric against hidden targets; lower error is better. '
    'Use np ops only; coefficients must come from params[0..4]. '
    'Guard divisions (e.g. a + 1e-10).'
)

KE_SYSTEM_PROMPT_1D = (
    "You will be shown Python code ending with an incomplete function that maps "
    "three numpy arrays (a, b, c) and a parameter vector params to an output array. "
    "Each earlier version has a docstring with its results: the score (higher is "
    "better, 0 is perfect), the relative error, the error on held-out data, and the "
    "fitted value of every parameter it uses.\n\n"
    "How params work:\n"
    "- params[0] to params[4] are five free constants, fitted automatically to "
    "minimise the error. Write the shape of the function; all numeric coefficients "
    "must come from params.\n"
    "- A parameter can appear anywhere, including as an exponent, e.g. a ** params[2].\n"
    "- Each index is one independent constant. Reusing an index in two terms forces "
    "them to share one value; use different indices for terms that should vary "
    "independently.\n"
    "- Only params[0] to params[4] exist.\n\n"
    "Respond in TWO parts:\n"
    "1. First write a short diagnosis in plain prose, 2-4 sentences: how the earlier "
    "versions scored, what their fitted parameters suggest (for example, a parameter "
    "marked unused or fitted to about zero marks a term that does nothing), and the "
    "single change you will make.\n"
    "2. Then provide the function body inside a single ```python ... ``` block. "
    "Inside the fence, write ONLY executable Python statements (assignments and "
    "a `return`). Do NOT include the `def` line, a docstring, or `#` comments.\n\n"
    "Rules for the code inside the fence:\n"
    "- Inputs a, b, c are numpy arrays of equal shape; return an array of the same shape.\n"
    "- All numerical coefficients must come from params[0]..params[4].\n"
    "- Use np (numpy) operations only.\n"
    "- Guard divisions (e.g. a + 1e-10)."
)


KE_EF_SEEDS_1D = [
    """\
    return params[0] * np.ones_like(a)
""",
]

KE_EF_PROMPT_DOCSTRING_1D = (
    'Vectorized array function of arrays a, b, c; return an array of the same shape. '
    'Scored by an error metric against hidden targets; lower error is better. '
    'Use np ops only; coefficients must come from params[0..4]. '
    'Guard divisions and roots.'
)

KE_EF_SYSTEM_PROMPT_1D = (
    "You will be shown Python code ending with an incomplete function that maps "
    "three numpy arrays (a, b, c) and a parameter vector params to an output array. "
    "Each earlier version has a docstring with its results: the score (higher is "
    "better, 0 is perfect), the relative error, the error on held-out data, and the "
    "fitted value of every parameter it uses.\n\n"
    "How params work:\n"
    "- params[0] to params[4] are five free constants, fitted automatically to "
    "minimise the error. Write the shape of the function; all numeric coefficients "
    "must come from params.\n"
    "- A parameter can appear anywhere, including as an exponent, e.g. a ** params[2].\n"
    "- Each index is one independent constant. Reusing an index in two terms forces "
    "them to share one value; use different indices for terms that should vary "
    "independently.\n"
    "- Only params[0] to params[4] exist.\n\n"
    "Respond in TWO parts:\n"
    "1. First write a short diagnosis in plain prose, 2-4 sentences: how the earlier "
    "versions scored, what their fitted parameters suggest (for example, a parameter "
    "marked unused or fitted to about zero marks a term that does nothing), and the "
    "single change you will make.\n"
    "2. Then provide the function body inside a single ```python ... ``` block. "
    "Inside the fence, write ONLY executable Python statements (assignments and "
    "a `return`). Do NOT include the `def` line, a docstring, or `#` comments.\n\n"
    "Rules for the code inside the fence:\n"
    "- Inputs a, b, c are numpy arrays of equal shape; return an array of the same shape.\n"
    "- All numerical coefficients must come from params[0]..params[4].\n"
    "- Use np (numpy) operations only.\n"
    "- The inputs span a wide dynamic range; guard divisions and roots.\n\n"
    "Hints about the search space, not the answer:\n"
    "- A constant output is the baseline to beat.\n"
    "- Low powers of a single input are worth trying before combinations."
)


def run_ke_1d(
    max_samples: int | None = None,
    target_score: float = -1e-5,
    backend: str = 'ollama',
    llm_model: str = 'codellama',
    llm_host: str = 'http://localhost:11434',
    temperature: float = 0.7,
    max_tokens: int = 256,
    tensor_parallel_size: int = 1,
    reasoning_effort: str | None = None,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    save_dir: str | None = None,
    n_electrons: int = 1,
    n_potentials: int = 100,
    n_grid: int = 500,
    seed: int = 0,
    n_test: int = 0,
    timeout_seconds: int = 120,
    enhancement: bool = False,
    unconstrained: bool = False,
) -> None:
    """Run FunSearch to discover a 1D non-interacting kinetic energy functional."""
    if save_dir is None:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_dir = os.path.join(
            'results_ke_1d',
            f'N{n_electrons}_g{n_grid}_p{n_potentials}_s{seed}'
            f'{"_ef" if enhancement else "_unc" if unconstrained else ""}'
            f'_{stamp}')
    spec_name = 'ke_spec_ef_1d.py' if enhancement else 'ke_spec_1d.py'
    spec_path = os.path.join(os.path.dirname(__file__), spec_name)
    with open(spec_path) as f:
        specification = f.read()

    data = precompute_ke_1d_reference(
        n_electrons=n_electrons,
        n_potentials=n_potentials,
        n_grid=n_grid,
        seed=seed,
        n_test=n_test,
    )
    if unconstrained:
        data['scale_penalty_w'] = 0.0
        data['neg_penalty_w'] = 0.0
    inputs = [(data,)]
    config = config_lib.Config()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, 'ke_settings.json'), 'w') as f:
            json.dump({
                'n_electrons': n_electrons,
                'n_potentials': n_potentials,
                'n_grid': n_grid,
                'seed': seed,
                'n_test': n_test,
                'enhancement': enhancement,
                'unconstrained': unconstrained,
            }, f, indent=2)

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
        timeout_seconds=timeout_seconds,
        seeds=([] if unconstrained else
               KE_EF_SEEDS_1D if enhancement else KE_SEEDS_1D),
        prompt_docstring=(KE_EF_PROMPT_DOCSTRING_1D if enhancement
                          else KE_PROMPT_DOCSTRING_1D),
        system_prompt=(KE_EF_SYSTEM_PROMPT_1D if enhancement
                       else KE_SYSTEM_PROMPT_1D),
    )

    try:
        from cordel import ke_plots
        for path in ke_plots.plot_run(save_dir):
            print(f'  plot: {path}')
    except Exception as e:
        print(f'\nPlots skipped ({type(e).__name__}: {e}). Regenerate with: '
              f'python -m cordel.ke_plots {save_dir}')


NOF_SEEDS = [
    """\
    ab = np.maximum(a * b, 0.0)
    return (params[0] * ab, params[1] * ab, params[2] * np.sqrt(ab))
""",
    """\
    ab = np.maximum(a * b, 0.0)
    return (params[0] * ab + params[1] * (1.0 - a) * (1.0 - b),
            params[2] * ab,
            params[3] * np.sqrt(ab))
""",
]

NOF_SEEDS_MINIMAL = []

NOF_SEED_SETS = {'strong': NOF_SEEDS, 'minimal': NOF_SEEDS_MINIMAL}

NOF_AB_PROMPT_DOCSTRING = (
    'Vectorized function of arrays a, b in [0, 1] with a >= b, returning a tuple '
    'of three arrays of the same shape. Scored by relative error against three '
    'hidden targets plus an inequality penalty; params[0..4] are fitted '
    'automatically. All three targets vanish as a*b goes to zero. Fractional '
    'powers are worth trying. Guard divisions and roots '
    '(e.g. np.sqrt(np.maximum(a * b, 0.0))).'
)

NOF_AB_SYSTEM_PROMPT = (
    "You will be shown Python code ending with an incomplete function that maps "
    "two numpy arrays (a, b) and a parameter vector params to a tuple of three "
    "output arrays. Each earlier version has a docstring with its results: the "
    "score (higher is better, 0 is perfect), the relative error of each of the "
    "three outputs, an inequality penalty, and the fitted value of every "
    "parameter it uses. When the rows come from several datasets the errors are "
    "listed per dataset, and one set of params must fit every dataset at once.\n\n"
    "How params work:\n"
    "- params[0] to params[4] are five free constants, fitted automatically to "
    "minimise the error. Write the shape of the function; all numeric "
    "coefficients must come from params.\n"
    "- A parameter can appear anywhere, including as an exponent, e.g. "
    "a ** params[2].\n"
    "- Each index is one independent constant. Reusing an index in two terms "
    "forces them to share one value; use different indices for terms that "
    "should vary independently.\n"
    "- Only params[0] to params[4] exist.\n\n"
    "First write a short diagnosis in plain prose, 2-4 sentences: which output "
    "has the largest error, what the fitted parameters of the earlier versions "
    "suggest (for example, a parameter fitted to about zero marks a term that "
    "does nothing), and the single change you will make.\n\n"
    "Then give the function body in one ```python block that starts at the "
    "beginning of a line, not indented and not inside a list. Write only "
    "executable statements and a return: no def line, docstring, or comments.\n\n"
    "Rules for the code:\n"
    "- a and b are arrays in [0, 1] with a >= b on every row; return a tuple of "
    "exactly three arrays, each the same shape as a.\n"
    "- Use np (numpy) operations only.\n"
    "- Guard divisions and roots, e.g. np.sqrt(np.maximum(a * b, 0.0)).\n\n"
    "Hints about the search space, not the answer:\n"
    "- All three targets vanish as a*b goes to zero.\n"
    "- Fractional powers are worth trying, not only polynomials."
)

NOF_BEYOND_PROMPT_DOCSTRING = (
    'Vectorized function of arrays a, b, c, d in [0, 1], real arrays u, v, w, and '
    'four indicator arrays tJ, tK, tL, tQ that are 1 on the rows of one channel and '
    '0 elsewhere. Return ONE array of the same shape. Scored by the relative error '
    'of each channel plus the error of a hidden linear total over all rows of a '
    'sample; params[0..15] are fitted automatically. On tJ, tK and tL rows only a and '
    'b are set and the targets vanish as a*b goes to zero; on tQ rows all of '
    'a, b, c, d, u, v, w are set. Fractional powers are worth trying. Guard divisions '
    'and roots (e.g. np.sqrt(np.maximum(a * b, 0.0))).'
)

NOF_BEYOND_SYSTEM_PROMPT = (
    "You will be shown Python code ending with an incomplete function that maps "
    "eleven numpy arrays and a parameter vector params to ONE output array. The "
    "rows come from four different channels; tJ, tK, tL and tQ are indicators that "
    "are 1 on the rows of their channel and 0 on every other row, so a natural "
    "shape is tJ * (...) + tK * (...) + tL * (...) + tQ * (...).\n\n"
    "What each channel sees:\n"
    "- tJ, tK, tL rows: only a and b are set, both in [0, 1] with a >= b; c, d, u, "
    "v, w are zero. These three targets vanish as a*b goes to zero.\n"
    "- tQ rows: a, b, c, d are four occupations in [0, 1] and u, v, w are real "
    "quantities of the same row, any of which may be NEGATIVE. This target "
    "vanishes as a*b*c*d goes to zero.\n\n"
    "Because u, v and w may be negative, a fractional power of them is undefined "
    "and the whole candidate is discarded. Use them linearly, or inside "
    "np.abs(...), or multiply them by a power of the occupations; never write "
    "u ** params[k], np.power(v, params[k]) or np.sqrt(w).\n\n"
    "Each earlier version has a docstring with its results: the score (higher is "
    "better, 0 is perfect), the relative error of each of the four channels, the "
    "error of the total, and the fitted value of every parameter it uses.\n\n"
    "How params work:\n"
    "- params[0] to params[15] are sixteen free constants, fitted automatically to "
    "minimise the error. Write the shape of the function; all numeric coefficients "
    "must come from params.\n"
    "- A parameter can appear anywhere, including as an exponent.\n"
    "- Each index is one independent constant. Reusing an index in two terms forces "
    "them to share one value; use different indices for terms that should vary "
    "independently.\n"
    "- Only params[0] to params[15] exist. Writing params[16] or beyond raises "
    "an IndexError and the candidate is discarded.\n\n"
    "First write a short diagnosis in plain prose, 2-4 sentences: which channel has "
    "the largest error, what the fitted parameters suggest, and the single change "
    "you will make.\n\n"
    "Then give the function body in one ```python block that starts at the "
    "beginning of a line, not indented and not inside a list. Write only executable "
    "statements and a return: no def line, docstring, or comments.\n\n"
    "Rules for the code:\n"
    "- Return ONE array the same shape as a.\n"
    "- Use np (numpy) operations only.\n"
    "- Guard divisions and roots, e.g. np.sqrt(np.maximum(a * b, 0.0)).\n\n"
    "Hints about the search space, not the answer:\n"
    "- The four channels need not share a functional form.\n"
    "- Fractional powers are worth trying, not only polynomials."
)

NOF_INTER_AB_PROMPT_DOCSTRING = (
    'Vectorized function of arrays a, b in [0, 1] with a >= b and s in {0, 1} '
    'returning a tuple of three arrays of the same shape. Rows with s = 1 are scored by '
    'relative error against three hidden targets; rows with s = 0 have no targets and '
    'count only through a hidden linear total over all rows of the same sample; both '
    'kinds count in an inequality penalty. params[0..7] are fitted automatically. The '
    'three s = 1 targets vanish as a*b goes to zero. Fractional powers are worth trying. '
    'Guard divisions and roots (e.g. np.sqrt(np.maximum(a * b, 0.0))).'
)

NOF_INTER_AB_SYSTEM_PROMPT = (
    'You will be shown Python code ending with an incomplete function that maps three numpy arrays (a, b, s) and a parameter vector params to a tuple of three output arrays. s is 1 on some rows and 0 on the others. On rows with s = 1 each output is compared with a hidden target. Rows with s = 0 have no targets of their own: all rows of the same sample, both kinds, are combined by a fixed hidden linear rule into one total, and that total is compared with its hidden reference. Each earlier version has a docstring with its results: the score (higher is better, 0 is perfect), the relative error of each of the three outputs on the s = 1 rows, the relative error of the totals, an inequality penalty, and the fitted value of every parameter it uses. When the rows come from several datasets the errors are listed per dataset, and one set of params must fit every dataset at once.\n'
    '\n'
    'How params work:\n'
    '- params[0] to params[7] are eight free constants, fitted automatically to minimise the error. Write the shape of the function; all numeric coefficients must come from params.\n'
    '- A parameter can appear anywhere, including as an exponent, e.g. a ** params[2].\n'
    '- Each index is one independent constant. Reusing an index in two terms forces them to share one value; use different indices for terms that should vary independently.\n'
    '- Only params[0] to params[7] exist.\n'
    '\n'
    'First write a short diagnosis in plain prose, 2-4 sentences: which error is largest, what the fitted parameters of the earlier versions suggest (for example, a parameter fitted to about zero marks a term that does nothing), and the single change you will make.\n'
    '\n'
    'Then give the function body in one ```python block that starts at the beginning of a line, not indented and not inside a list. Write only executable statements and a return: no def line, docstring, or comments.\n'
    '\n'
    'Rules for the code:\n'
    '- a and b are arrays in [0, 1] with a >= b on every row and s is an array of 0 and 1; return a tuple of exactly three arrays, each the same shape as a.\n'
    '- Use np (numpy) operations only; np.where(s > 0.5, x, y) selects by s.\n'
    '- Guard divisions and roots, e.g. np.sqrt(np.maximum(a * b, 0.0)).\n'
    '\n'
    'Hints about the search space, not the answer:\n'
    '- The three s = 1 targets vanish as a*b goes to zero.\n'
    '- Fractional powers are worth trying, not only polynomials.'
)


NOF_QUAD_PROMPT_DOCSTRING = (
    'Vectorized function of arrays a, b, c, d in [0, 1] and real arrays u, v, w '
    'returning ONE array of the same shape. Scored by relative error against a hidden '
    'target plus the error of a hidden linear total over all rows of the same sample; '
    'params[0..7] are fitted automatically. The target vanishes as a*b*c*d goes to zero. '
    'Fractional powers are worth trying. Guard divisions and roots '
    '(e.g. np.sqrt(np.maximum(a * b, 0.0))).'
)

NOF_QUAD_SYSTEM_PROMPT = (
    "You will be shown Python code ending with an incomplete function that maps "
    "seven numpy arrays (a, b, c, d, u, v, w) and a parameter vector params to ONE "
    "output array. a, b, c, d lie in [0, 1] and are ordered: they belong to the same "
    "row in that order, and the target is not symmetric in them. u, v and w are real "
    "and can have either sign. Each earlier version has a docstring with its results: "
    "the score (higher is better, 0 is perfect), the relative error of the output, the "
    "relative error of a hidden linear total that combines all rows of the same sample, "
    "and the fitted value of every parameter it uses. When the rows come from several "
    "datasets the errors are listed per dataset, and one set of params must fit every "
    "dataset at once.\n\n"
    "How params work:\n"
    "- params[0] to params[7] are eight free constants, fitted automatically to "
    "minimise the error. Write the shape of the function; all numeric "
    "coefficients must come from params.\n"
    "- A parameter can appear anywhere, including as an exponent, e.g. "
    "a ** params[2].\n"
    "- Each index is one independent constant. Reusing an index in two terms "
    "forces them to share one value; use different indices for terms that "
    "should vary independently.\n"
    "- Only params[0] to params[7] exist.\n\n"
    "First write a short diagnosis in plain prose, 2-4 sentences: which error is "
    "larger, what the fitted parameters of the earlier versions suggest (for "
    "example, a parameter fitted to about zero marks a term that does nothing), "
    "and the single change you will make.\n\n"
    "Then give the function body in one ```python block that starts at the "
    "beginning of a line, not indented and not inside a list. Write only "
    "executable statements and a return: no def line, docstring, or comments.\n\n"
    "Rules for the code:\n"
    "- return ONE array, the same shape as a.\n"
    "- Use np (numpy) operations only.\n"
    "- Guard divisions and roots, e.g. np.sqrt(np.maximum(a * b, 0.0)); w can be "
    "near zero, so never divide by w alone.\n\n"
    "Hints about the search space, not the answer:\n"
    "- The target vanishes as a*b*c*d goes to zero.\n"
    "- Fractional powers are worth trying, not only polynomials."
)


def run_nof(
    max_samples: int | None = None,
    target_score: float = -1e-5,
    backend: str = 'ollama',
    llm_model: str = 'codellama',
    llm_host: str = 'http://localhost:11434',
    temperature: float = 0.7,
    max_tokens: int = 512,
    tensor_parallel_size: int = 1,
    reasoning_effort: str | None = None,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    top_p: float = 0.8,
    top_k: int = 20,
    dtype: str = 'bfloat16',
    enforce_eager: bool = True,
    expert_parallel: bool = False,
    kv_cache_dtype: str | None = None,
    save_dir: str | None = None,
    molecules: list[str] | None = None,
    basis: str = nof_data.DEFAULT_BASIS,
    r_range: tuple[float, float] = nof_data.DEFAULT_R_RANGE,
    n_geom: int = nof_data.DEFAULT_N_GEOM,
    rmin: float | None = None,
    rmax: float | None = nof_data.DEFAULT_RMAX,
    live_tol: float = 1e-3,
    method: str = 'fci',
    doci_orbitals: str = 'oo',
    use_mom: bool = True,
    calc_dir: str | None = None,
    seed_set: str = 'strong',
    energy_weight: float = 0.0,
    optimizer: str = 'Powell',
    full_d: bool = False,
    timeout_seconds: int = 120,
    inter: bool = False,
    quad: bool = False,
    quad_base: str = 'fci',
    beyond: bool = False,
) -> None:
    molecules = molecules or [nof_data.DEFAULT_MOLECULE]
    if save_dir is None:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        mode = ('_beyondjkl' if beyond else '_quad' if quad else
                '_inter' if inter else '')
        save_dir = os.path.join('nof_results',
                                f"{'+'.join(molecules)}_{basis}_{seed_set}{mode}_{stamp}")

    spec_name = ('nof_spec_beyond.py' if beyond else
                 'nof_spec_quad.py' if quad else
                 'nof_spec_inter_ab.py' if inter else 'nof_spec_ab.py')
    spec_path = os.path.join(os.path.dirname(__file__), spec_name)
    with open(spec_path) as f:
        specification = f.read()

    systems = [nof_data.precompute_nof_reference(
        molecule=molecule, basis=basis, r_range=r_range, n_geom=n_geom,
        rmin=rmin, rmax=rmax, live_tol=live_tol, method=method,
        doci_orbitals=doci_orbitals, use_mom=use_mom,
        calc_dir=calc_dir, inter=inter, quad=quad,
        quad_base=quad_base, beyond=beyond) for molecule in molecules]
    data = nof_data.stack_systems(systems)
    data['energy_w'] = energy_weight
    data['optimizer'] = optimizer
    data['full_d'] = full_d
    inputs = [(data,)]
    config = config_lib.Config()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, 'nof_settings.json'), 'w') as f:
            json.dump({'seed_set': seed_set, 'energy_w': energy_weight,
                       'optimizer': optimizer,
                       'full_d': full_d, 'systems': [{
                'molecule': s['molecule'],
                'basis': basis,
                'r_range': list(r_range),
                'n_geom': n_geom,
                'rmin': rmin,
                'rmax': rmax,
                'live_tol': live_tol,
                'method': method,
                'doci_orbitals': doci_orbitals,
                'use_mom': use_mom,
                'calc_dir': calc_dir,
                'r_values': s['r_values'].tolist(),
                'n_rows': int(s['features'].shape[0]),
                'pairs': s['pairs'],
                'scales': s['scales'] if quad else s['scales'].tolist(),
                'inter': inter,
                'quad': quad,
                'beyond': beyond,
                'quad_base': quad_base,
            } for s in systems]}, f, indent=2)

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
        top_p=top_p,
        top_k=top_k,
        dtype=dtype,
        enforce_eager=enforce_eager,
        expert_parallel=expert_parallel,
        kv_cache_dtype=kv_cache_dtype,
        save_dir=save_dir,
        timeout_seconds=timeout_seconds,
        seeds=NOF_SEED_SETS[seed_set],
        prompt_docstring=(NOF_BEYOND_PROMPT_DOCSTRING if beyond else
                          NOF_QUAD_PROMPT_DOCSTRING if quad else
                          NOF_INTER_AB_PROMPT_DOCSTRING if inter else
                          NOF_AB_PROMPT_DOCSTRING),
        system_prompt=(NOF_BEYOND_SYSTEM_PROMPT if beyond else
                       NOF_QUAD_SYSTEM_PROMPT if quad else
                       NOF_INTER_AB_SYSTEM_PROMPT if inter else
                       NOF_AB_SYSTEM_PROMPT),
    )

    try:
        from cordel import nof_plots
        for path in nof_plots.plot_run(save_dir):
            print(f'  plot: {path}')
    except Exception as e:
        print(f'\nPlots skipped ({type(e).__name__}: {e}). Regenerate with: '
              f'python -m cordel.nof_plots {save_dir}')


def cli() -> None:
    """Console-script entry point."""
    parser = argparse.ArgumentParser(
        description='CORDEL — LLM-guided functional discovery')

    parser.add_argument('--problem', choices=['nof', 'ke'], default='nof',
                        help='nof: 2-RDM cumulant functional  |  ke: 1D non-interacting kinetic energy functional (default: nof)')

    # --- backend ---
    parser.add_argument('--backend', choices=['ollama', 'vllm', 'claude'], default='ollama',
                        help='LLM backend (default: ollama). claude uses the Anthropic API '
                             'and reads the key from ANTHROPIC_API_KEY')
    parser.add_argument('--model', default=None,
                        help='Model name or local path. '
                             'Ollama default: codellama  |  claude default: claude-opus-5  '
                             '|  vLLM: required')
    parser.add_argument('--host', default='http://localhost:11434',
                        help='Ollama server URL (ignored for vllm, default: http://localhost:11434)')
    parser.add_argument('--tensor-parallel-size', type=int, default=1,
                        help='Number of GPUs for vLLM tensor parallelism (default: 1)')
    parser.add_argument('--reasoning-effort', choices=['low', 'medium', 'high', 'xhigh', 'max'],
                        default=None,
                        help='Reasoning effort for reasoning models; xhigh and max are '
                             'claude only (default: None = model default)')
    parser.add_argument('--max-model-len', type=int, default=4096,
                        help='Max token context length for vLLM KV cache (default: 4096)')
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.90,
                        help='Fraction of GPU memory vLLM may use (default: 0.90)')

    # --- sampling ---
    parser.add_argument('--temperature', type=float, default=0.9,
                        help='Sampling temperature (default: 0.9; not used by the claude backend)')
    parser.add_argument('--top-p', type=float, default=0.8,
                        help='Nucleus sampling cutoff for vLLM models without a reasoning '
                             'channel (default: 0.8)')
    parser.add_argument('--top-k', type=int, default=20,
                        help='Top-k sampling for vLLM models without a reasoning channel '
                             '(default: 20)')
    parser.add_argument('--dtype', default='bfloat16',
                        help="vLLM activation dtype; use 'auto' for quantized checkpoints "
                             "(default: bfloat16)")
    parser.add_argument('--no-enforce-eager', action='store_true',
                        help='Let vLLM capture CUDA graphs, which is faster but uses more '
                             'memory (default: eager mode, as before)')
    parser.add_argument('--expert-parallel', action='store_true',
                        help='Enable vLLM expert parallelism for mixture-of-experts models '
                             'across several GPUs (default: off)')
    parser.add_argument('--kv-cache-dtype', default=None,
                        help="KV cache dtype, e.g. fp8, to fit longer context (default: "
                             "vLLM's own default)")
    parser.add_argument('--max-tokens', type=int, default=None,
                        help='Max tokens per completion (default: 512, or 16000 for claude)')

    # --- stopping ---
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Stop after N accepted LLM samples (default: no limit)')
    parser.add_argument('--target-score', type=float, default=-1e-5,
                        help='Stop when best score >= this value (default: -1e-5)')

    # --- ke problem ---
    parser.add_argument('--n-electrons', type=int, default=1,
                        help='Number of fermions in the 1D box (ke, default: 1)')
    parser.add_argument('--n-potentials', type=int, default=100,
                        help='Number of reference potentials (ke, default: 100)')
    parser.add_argument('--n-grid', type=int, default=500,
                        help='Grid points in the 1D box (ke, default: 500)')
    parser.add_argument('--seed', type=int, default=0,
                        help='RNG seed for reference potentials (ke, default: 0)')
    parser.add_argument('--n-test', type=int, default=0,
                        help='Held-out reference potentials, fitted on none and '
                             'reported alongside the training error (ke, '
                             'default: 0 = no split)')
    parser.add_argument('--ke-unconstrained', action='store_true',
                        help='drop the scaling-homogeneity penalty from the '
                             'scorer, so nothing constrains the functional '
                             'form (ke, default: off)')
    parser.add_argument('--ke-enhancement', action='store_true',
                        help='search the enhancement factor F of '
                             'T = (pi^2/6) int n^3 F over the dimensionless '
                             'reduced gradients, so the scaling law holds by '
                             'construction (ke, default: off)')

    # --- timeout ---
    parser.add_argument('--timeout', type=int, default=600,
                        help='Per-evaluation timeout in seconds (default: 600)')

    # --- nof problem ---
    parser.add_argument('--nof-molecule', nargs='+', default=[nof_data.DEFAULT_MOLECULE],
                        choices=sorted(nof_scf.GEOMETRIES),
                        help='Geometries scanned by FCI; several names fit one functional '
                             'with one set of params to all of them jointly (nof, default: '
                             'H4_linear)')
    parser.add_argument('--nof-basis', default=nof_data.DEFAULT_BASIS,
                        help='Basis set (nof, default: 6-31g)')
    parser.add_argument('--nof-n-geom', type=int, default=nof_data.DEFAULT_N_GEOM,
                        help='Geometries in the full R grid (nof, default: 100)')
    parser.add_argument('--nof-rmin', type=float, default=None,
                        help='Lower bond-length bound in Angstrom (nof, default: none)')
    parser.add_argument('--nof-rmax', type=float, default=nof_data.DEFAULT_RMAX,
                        help='Upper bond-length bound in Angstrom (nof, default: none, all geometries)')
    parser.add_argument('--nof-live-tol', type=float, default=1e-3,
                        help='Drop rows with sqrt(n_p*n_q) below this (nof, default: 1e-3)')
    parser.add_argument('--nof-beyond', action='store_true',
                        help='one joint search over J, K, L and the four-index '
                             'elements, scored on the fully reconstructed energy')
    parser.add_argument('--nof-quad-base', default='fci',
                        help="baseline the four-index law is added to: 'fci' keeps every "
                             "other 2-RDM element at its reference value, 'pnof5' builds "
                             'them from the mean field and the PNOF5 J/K/L, and a run '
                             'directory uses that run\'s discovered J/K/L law, so that '
                             'the energy is a full prediction')
    parser.add_argument('--nof-method', choices=['fci', 'doci'], default='fci',
                        help='reference wavefunction for the 2-RDM scan; doci is '
                             'seniority zero, for which the J/K/L ansatz is exact')
    parser.add_argument('--nof-doci-orbitals', choices=['oo', 'hf'], default='oo',
                        help='orbitals for --nof-method doci; oo optimises them, '
                             'hf keeps the RHF set and is only a control')
    parser.add_argument('--nof-no-mom', action='store_true',
                        help='Disable sequential MOM in the SCF scan (nof)')
    parser.add_argument('--nof-data-dir', default=None,
                        help='Read a precomputed SyNOF scan directory instead of '
                             'running FCI here (nof, default: compute)')
    parser.add_argument('--nof-inter', action='store_true',
                        help='Also predict J/K/L between orbitals of different pairs; those '
                             'rows are scored only through the predicted energy (nof, '
                             'default: off, intra-pair rows only)')
    parser.add_argument('--nof-quad', action='store_true',
                        help='Fit the four-index 2-RDM elements between two pairs from '
                             'occupations and Hamiltonian integrals instead of the J/K/L '
                             'blocks (nof, default: off)')
    parser.add_argument('--nof-energy-weight', type=float, default=0.0,
                        help='weight of the energy error in the loss (nof, '
                             'default: 0.0 = cumulant blocks only)')
    parser.add_argument('--nof-optimizer', choices=['Powell', 'Nelder-Mead'],
                        default='Powell',
                        help='optimizer used to fit params per candidate (nof, '
                             'default: Powell)')
    parser.add_argument('--nof-full-d', action='store_true',
                        help='enforce the full D condition inside the fit, not only in the final polish (nof, default: off)')
    parser.add_argument('--nof-seeds', choices=sorted(NOF_SEED_SETS), default='strong',
                        help='strong: seed the islands with the known functional '
                             'form  |  minimal: start only from the dummy body so '
                             'the search must find it (nof, default: strong)')

    # --- output ---
    parser.add_argument('--save-dir', default=None,
                        help='Directory for results '
                             '(default: nof_results/<molecule>_<basis>_<seeds>_<time>)')

    args = parser.parse_args()

    if args.model is None:
        args.model = {'ollama': 'codellama', 'claude': 'claude-opus-5'}.get(args.backend)
    if args.model is None:
        parser.error('--model is required for the vllm backend')
    if args.max_tokens is None:
        args.max_tokens = 16000 if args.backend == 'claude' else 512

    if args.problem == 'ke':
        if args.ke_enhancement and args.ke_unconstrained:
            parser.error('--ke-enhancement already satisfies the scaling law by '
                         'construction; --ke-unconstrained does not apply')
        run_ke_1d(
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
            n_electrons=args.n_electrons,
            n_potentials=args.n_potentials,
            n_grid=args.n_grid,
            seed=args.seed,
            n_test=args.n_test,
            timeout_seconds=args.timeout,
            enhancement=args.ke_enhancement,
            unconstrained=args.ke_unconstrained,
        )
        return

    if args.nof_data_dir is not None and len(args.nof_molecule) > 1:
        parser.error('--nof-data-dir reads one stored scan, so it takes a single '
                     '--nof-molecule')
    run_nof(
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
        top_p=args.top_p,
        top_k=args.top_k,
        dtype=args.dtype,
        enforce_eager=not args.no_enforce_eager,
        expert_parallel=args.expert_parallel,
        kv_cache_dtype=args.kv_cache_dtype,
        save_dir=args.save_dir,
        molecules=args.nof_molecule,
        basis=args.nof_basis,
        n_geom=args.nof_n_geom,
        rmin=args.nof_rmin,
        rmax=args.nof_rmax,
        live_tol=args.nof_live_tol,
        method=args.nof_method,
        doci_orbitals=args.nof_doci_orbitals,
        use_mom=not args.nof_no_mom,
        calc_dir=args.nof_data_dir,
        seed_set=args.nof_seeds,
        energy_weight=args.nof_energy_weight,
        optimizer=args.nof_optimizer,
        full_d=args.nof_full_d,
        timeout_seconds=args.timeout,
        inter=args.nof_inter,
        quad=args.nof_quad,
        beyond=args.nof_beyond,
        quad_base=args.nof_quad_base,
    )


if __name__ == '__main__':
    cli()
