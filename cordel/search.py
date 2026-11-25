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
    no_thinking: bool = False,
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
            no_thinking=no_thinking,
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
            no_thinking=no_thinking,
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

NOF_SEEDS_MULLER = [
    """\
    ab = np.maximum(a * b, 1e-300)
    return (0.0 * ab, ab - ab ** (0.5 * params[0]), 0.0 * ab)
""",
    """\
    ab = np.maximum(a * b, 1e-300)
    return (params[1] * ab, ab - ab ** (0.5 * params[0]), 0.0 * ab)
""",
]

NOF_SEEDS_EXACT = [
    """\
    ab = np.maximum(a * b, 1e-300)
    fJ = (-(a * (1 - a) + b * (1 - b)) / 9.0
          + (params[1] - 0.010581) * (a + b - 1.4)
          + (params[2] - 0.004995) * (ab + (a * a + b * b) / 18.0 - 49.0 / 90.0))
    return (fJ, (params[3] - 0.000828) * (ab - np.sqrt(ab)), params[4] * np.sqrt(ab))
""",
]

NOF_RESIDUAL_SEEDS = [
    """\
    z = np.zeros_like(a)
    return (z, z, z)
""",
]

NOF_RESIDUAL_NOTE = (
    "\nIn this run the three outputs are CORRECTIONS added to a fixed "
    "baseline, not the quantities themselves: output 1 is added to "
    "-2*a*b, output 2 to a*b, and output 3 to sqrt(a*b). Returning three "
    "zeros reproduces the baseline exactly and is the score to beat. Model "
    "the residual the baseline leaves, and prefer corrections that vanish "
    "where the baseline is already accurate.\n"
)

NOF_RESIDUAL_DOC = (' The three outputs are corrections added to the baseline '
                    '(-2*a*b, a*b, sqrt(a*b)); three zeros reproduce it.')


NOF_PENALTY_NOTE = (
        ""
        )
#NOF_PENALTY_NOTE = (
#    "\n\nHow the score is built in this run (every earlier version lists the four terms):\n"
#    "score = -(fit + sum + ineq + total). fit is the relative error of the three "
#    "outputs. The other three are penalties that are zero when their condition holds:\n"
#    "- sum depends on output 1 only. The rows are grouped into samples, and for each "
#    "sample the sum of output 1 over its rows must equal a fixed value set by the data.\n"
#    "- ineq depends on outputs 1 and 2 only. On every row it requires "
#    "4*a*b + 2*out1 >= abs(2*out2 - 2*a*b).\n"
#    "- total is how much a hidden total built from all three outputs is worse than a "
#    "fixed reference; it is zero when the total matches or beats the reference.\n"
#    "A nonzero penalty does not discard a candidate, but it lowers the score by its "
#    "value. Fix the largest term first."
#)



NOF_INTER_SEEDS = [
    """\
    ab = np.maximum(a * b, 0.0)
    z = np.zeros_like(a)
    return (np.where(s > 0.5, params[0] * ab, z),
            np.where(s > 0.5, params[1] * ab, z),
            np.where(s > 0.5, params[2] * np.sqrt(ab), z))
""",
    """\
    ab = np.maximum(a * b, 0.0)
    phi = np.sqrt(np.maximum(a * (1.0 - a) * b * (1.0 - b), 0.0))
    z = np.zeros_like(a)
    return (np.where(s > 0.5, params[0] * ab, z),
            np.where(s > 0.5, params[1] * ab, z),
            np.where(s > 0.5, params[2] * np.sqrt(ab), params[3] * phi))
""",
]


NOF_SEED_SETS = {'strong': NOF_SEEDS, 'minimal': NOF_SEEDS_MINIMAL,
                 'muller': NOF_SEEDS_MULLER, 'exact': NOF_SEEDS_EXACT}

NOF_AB_PROMPT_DOCSTRING = (
    'Vectorized function of arrays a, b in [0, 1] with a >= b, returning a tuple '
    'of three arrays of the same shape. Scored by relative error against three '
    'hidden targets plus an inequality penalty; params[0..4] are fitted '
    'automatically. Fractional '
    'powers are worth trying. Guard divisions and roots '
    '(e.g. np.sqrt(np.maximum(a * b, 0.0))).'
)

NOF_AB_SYSTEM_PROMPT = (
    "The problem: a and b are the natural orbital occupation numbers per spin of "
    "one orbital pair, both in [0, 1] with a >= b. Your function returns out1, "
    "out2, out3, the J, K and L coefficients of the two-particle cumulant for that "
    "pair. Together they reconstruct the two-particle reduced density matrix Gamma "
    "and the total electronic energy. The goal is a functional whose energy matches "
    "the reference energies of the data while Gamma stays N-representable.\n\n"
    "You will be shown Python code ending with an incomplete function. Each earlier "
    "version has a docstring with its results: the score (higher is better, 0 is "
    "perfect), the relative error of each of the three outputs, the four terms of "
    "the score, and the fitted value of every parameter it uses.\n\n"
    "How the score is built:\n"
    "score = -(fit + trace + eig + energy). fit is the relative error of the three "
    "outputs against the exact cumulant. The other three are penalties that are "
    "zero when their condition holds:\n"
    "- trace: at every geometry Tr Gamma must equal N(N-1). It depends on out1 (J) "
    "only: the sum of out1 over the orbital pairs of a geometry must equal a fixed "
    "value set by the occupations.\n"
    "- eig: the D matrix must have no negative eigenvalue. It has two parts. "
    "On every pair, out1 and out2 (J and K) must satisfy "
    "4*a*b + 2*out1 >= abs(2*out2 - 2*a*b). "
    "In addition, at every geometry the matrix with 2*a_p on the diagonal and "
    "2*out3 (with its sign) between orbitals p and q must have no negative "
    "eigenvalue. This second part couples all pairs at once; "
    "abs(out3) <= sqrt(a*b) on each pair is necessary but not sufficient.\n"
    "- energy: the energy error against the reference energies of the data; it is "
    "zero only when the functional reproduces them.\n"
    "A nonzero penalty does not discard a candidate, but it lowers the score by its "
    "value. Fix the largest term first.\n\n"
    "How params work:\n"
    "- params[0] to params[4] are five free constants, fitted automatically to "
    "maximise the score. Write the shape of the function; all numeric "
    "coefficients must come from params.\n"
    "- A parameter can appear anywhere, including as an exponent, e.g. "
    "a ** params[2].\n"
    "- Each index is one independent constant. Reusing an index in two terms "
    "forces them to share one value; use different indices for terms that "
    "should vary independently.\n"
    "- Only params[0] to params[4] exist.\n\n"
    "First write a short diagnosis in plain prose, 2-4 sentences: which term of "
    "the score is largest and what you will change.\n\n"
    "Then give the function body in one ```python block that starts at the "
    "beginning of a line, not indented and not inside a list. Write only "
    "executable statements and a return: no def line, docstring, or comments.\n\n"
    "Rules for the code:\n"
    "- Return a tuple of exactly three arrays, each the same shape as a.\n"
    "- Use np (numpy) operations only.\n"
)
#NOF_AB_SYSTEM_PROMPT = (
#    "You will be shown Python code ending with an incomplete function that maps "
#    "two numpy arrays (a, b) and a parameter vector params to a tuple of three "
#    "output arrays. Each earlier version has a docstring with its results: the "
#    "score (higher is better, 0 is perfect), the relative error of each of the "
#    "three outputs, an inequality penalty, and the fitted value of every "
#    "parameter it uses. When the rows come from several datasets the errors are "
#    "listed per dataset, and one set of params must fit every dataset at once.\n\n"
#    "How params work:\n"
#    "- params[0] to params[4] are five free constants, fitted automatically to "
#    "minimise the error. Write the shape of the function; all numeric "
#    "coefficients must come from params.\n"
#    "- A parameter can appear anywhere, including as an exponent, e.g. "
#    "a ** params[2].\n"
#    "- Each index is one independent constant. Reusing an index in two terms "
#    "forces them to share one value; use different indices for terms that "
#    "should vary independently.\n"
#    "- Only params[0] to params[4] exist.\n\n"
#    "First write a short diagnosis in plain prose, 2-4 sentences: which output "
#    "has the largest error and what you will change.\n\n"
#    "Then give the function body in one ```python block that starts at the "
#    "beginning of a line, not indented and not inside a list. Write only "
#    "executable statements and a return: no def line, docstring, or comments.\n\n"
#    "Rules for the code:\n"
#    "- a and b are arrays in [0, 1] with a >= b on every row; return a tuple of "
#    "exactly three arrays, each the same shape as a.\n"
#    "- Use np (numpy) operations only.\n"
#    "- Guard divisions and roots, e.g. np.sqrt(np.maximum(a * b, 0.0)).\n\n"
#    "Hints about the search space, not the answer:\n"
#    "- Fractional powers are worth trying, not only polynomials."
#)

NOF_API_GATE_HARD = (
    "- POSITIVE SEMIDEFINITENESS IS A HARD GATE. A candidate whose D has a "
    "negative eigenvalue scores -inf and is discarded whatever its fit error. "
    "If a version reports 'REJECTED: D not positive semidefinite', its shape is "
    "unusable and must be changed, not merely rescaled.\n"
)

NOF_API_GATE_SOFT = (
    "- Positive semidefiniteness is reported but not enforced. A candidate "
    "whose D has a negative eigenvalue reports 'WARNING: D not positive "
    "semidefinite' and keeps its score; treat it as a defect to remove, not a "
    "disqualification.\n"
)

NOF_API_ENERGY = (
    "- The score also contains the energy error: the J, K and L you return are "
    "contracted with the Hamiltonian integrals to predict a total energy at "
    "every geometry, and the mean absolute deviation from the reference energy "
    "enters the score alongside the fit error. Reducing the three output errors "
    "does not automatically reduce it; a shape can fit the targets well and "
    "still predict a poor energy curve.\n"
)

NOF_API_DOC_SCORE = 'Scored by the mean relative error of the three outputs.'
NOF_API_DOC_ENERGY = (' The score also includes the error of the total energy '
                      'predicted from J, K and L.')
NOF_API_DOC_GATE = ('A candidate that is not positive semidefinite is rejected '
                    'outright, not penalised.')
NOF_API_DOC_GATE_SOFT = ('A candidate that is not positive semidefinite is '
                         'flagged but keeps its score.')


NOF_API_PROMPT_DOCSTRING = (
    'Vectorized function of arrays a, b in [0, 1] with a >= b, returning a tuple '
    'of three arrays (J, K, L) of the same shape. params[0..4] are fitted '
    'automatically. Scored by the mean relative error of the three outputs. Two '
    'physical conditions are checked on the 2-RDM rebuilt from them: the trace '
    'must equal N(N-1), and the matrix must be positive semidefinite. A '
    'candidate that is not positive semidefinite is rejected outright, not '
    'penalised. All three targets vanish as a*b goes to zero. Fractional powers '
    'are worth trying. Guard divisions and roots '
    '(e.g. np.sqrt(np.maximum(a * b, 0.0))).'
)

NOF_API_SYSTEM_PROMPT = (
    "You will be shown Python code ending with an incomplete function that maps "
    "two numpy arrays (a, b) and a parameter vector params to a tuple of three "
    "output arrays (J, K, L). Each earlier version has a docstring with its "
    "results: the score (higher is better, 0 is perfect), the relative error of "
    "each of the three outputs, an inequality penalty, the trace error, the "
    "most negative eigenvalue, and the fitted value of every parameter it "
    "uses.\n\n"
    "What is being scored:\n"
    "- a and b are per-spin natural occupation numbers of two orbitals in the "
    "same electron pair, sorted so a >= b.\n"
    "- The three outputs are cumulant blocks of a two-electron reduced density "
    "matrix: J is the ppqq (direct) block, K is pqqp (exchange), L is pqpq "
    "(transfer).\n"
    "- They are placed into a 2-RDM D, which must satisfy two conditions: its "
    "trace equals N(N-1) for N electrons, and it is positive semidefinite.\n"
    "- POSITIVE SEMIDEFINITENESS IS A HARD GATE. A candidate whose D has a "
    "negative eigenvalue scores -inf and is discarded whatever its fit error. "
    "If a version reports 'REJECTED: D not positive semidefinite', its shape is "
    "unusable and must be changed, not merely rescaled.\n"
    "- A sufficient way to stay inside the gate is to keep the 2x2 sector "
    "spanned by each orbital pair non-negative, which requires J*K >= L**2 "
    "pointwise with J and K of opposite sign to each other as the targets "
    "demand.\n\n"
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
    "has the largest error, whether the previous version was rejected and why, "
    "what the fitted parameters suggest (a parameter fitted to about zero marks "
    "a term that does nothing), and the single change you will make.\n\n"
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
    "- Fractional powers are worth trying, not only polynomials.\n"
    "- On some datasets a and b are complementary, a + b = 1 on every row; when "
    "the fitted exponents of J and K come out nearly equal this is worth "
    "exploiting, because the three targets then depend on one variable only."
)

NOF_AB_PHYSICS_PROMPT_DOCSTRING = (
    'Vectorized function of arrays a, b in [0, 1] with a >= b, returning a tuple of '
    'three arrays of the same shape. a and b are natural orbital occupation numbers '
    'per spin; the three outputs are the J, K and L blocks of the two-particle '
    'cumulant for that orbital pair. The score is dominated by the error of the total '
    'electronic energy, a fixed linear contraction of the three blocks with the '
    "molecule's two-electron integrals. params[0..4] are fitted automatically. All "
    'three blocks vanish as a*b goes to zero. Guard divisions and roots '
    '(e.g. np.sqrt(np.maximum(a * b, 0.0))).'
)

NOF_AB_PHYSICS_SYSTEM_PROMPT = (
    "You will be shown Python code ending with an incomplete function that maps two "
    "numpy arrays (a, b) and a parameter vector params to a tuple of three output "
    "arrays.\n\n"
    "The physical setting: a and b are natural orbital occupation numbers per spin, "
    "both in [0, 1] with a >= b. The three outputs are the J, K and L blocks of the "
    "two-particle cumulant for that pair of orbitals. The total electronic energy is "
    "a fixed linear contraction of these blocks with the two-electron integrals of "
    "the molecule. The energy error is therefore NOT a uniform average of the block "
    "errors: a block multiplying a large integral matters far more than one "
    "multiplying a small integral, and errors in different blocks can cancel in the "
    "total.\n\n"
    "YOUR OBJECTIVE IS THE ENERGY ERROR. A known reference functional reaches an "
    "energy error of {baseline:.4g} on this system. Getting below that number is the "
    "goal. The three block errors are reported as diagnostics; a candidate with "
    "smaller block errors and a larger energy error is a step backwards.\n\n"
    "The reconstructed two-particle density matrix must stay positive semidefinite. "
    "{gate} The reference functional sits exactly on the edge of that "
    "constraint, so lowering the energy by pushing further in the same direction "
    "leaves the physical region; a genuine improvement has to come from a different "
    "shape, not a larger coefficient.\n\n"
    "Each earlier version has a docstring with its results: the score, the relative "
    "error of each block, the energy error with the reference value beside it, the "
    "inequality penalty, and the fitted value of every parameter it uses.\n\n"
    "How params work:\n"
    "- params[0] to params[4] are five free constants, fitted automatically to "
    "minimise the score. Write the shape of the function; all numeric coefficients "
    "must come from params.\n"
    "- A parameter can appear anywhere, including as an exponent, e.g. a ** params[2].\n"
    "- Each index is one independent constant. Reusing an index in two terms forces "
    "them to share one value; use different indices for terms that should vary "
    "independently.\n"
    "- Only params[0] to params[4] exist.\n\n"
    "First write a short diagnosis in plain prose, 2-4 sentences: where the energy "
    "error is coming from, what the fitted parameters of the earlier versions "
    "suggest, and the single change you will make to lower the energy.\n\n"
    "Then give the function body in one ```python block that starts at the beginning "
    "of a line, not indented and not inside a list. Write only executable statements "
    "and a return: no def line, docstring, or comments.\n\n"
    "Rules for the code:\n"
    "- Return a tuple of exactly three arrays, each the same shape as a.\n"
    "- Use np (numpy) operations only.\n"
    "- Guard divisions and roots, e.g. np.sqrt(np.maximum(a * b, 0.0)).\n\n"
    "Hints about the search space, not the answer:\n"
    "- All three blocks vanish as a*b goes to zero.\n"
    "- Fractional powers are worth trying, not only polynomials.\n"
    "- The three blocks need not share a functional form."
    "Four facts about this data, measured rather than assumed:\n- Block error and energy error are different objectives. Reproducing the three blocks exactly gives an energy error of {exact:.4g}, while the reference functional PNOF5 reaches {baseline:.4g} on this system. Driving the block errors down is therefore not by itself evidence of progress.\n- Within a fitted pair the two occupations very nearly sum to one: |1 - (a + b)| stays below {closure:.2g} everywhere in this data. That small deviation is where the reference functional's error originates.\n- The error is not spread evenly. {short:.0%} of the reference's total deviation comes from rows where the two occupations are far apart, mean a - b of {gap:.3g}. Where they are close, mean a - b of {gap_cold:.3g}, the reference is already accurate. A term that is large at a = b therefore acts where it is least needed; a correction scaling with a - b acts where the error is.\n- The third output is a magnitude. Its physical sign is a property of the wavefunction, is removed from the target before fitting and restored during reconstruction, so return a non-negative magnitude and do not try to produce sign structure."
)


NOF_INTER_PHYSICS_PROMPT_DOCSTRING = (
    'Vectorized function of arrays a, b in [0, 1] with a >= b, c in [0, 1] and '
    's in {0, 1}, returning a tuple of three arrays of the same shape. a and b are '
    'natural orbital occupation numbers per spin; the three outputs are the J, K and '
    'L blocks of the two-particle cumulant for that orbital pair. s = 1 when the two '
    'orbitals share a geminal and s = 0 when they do not; c is 0 when s = 1 and is '
    'the share of exchange running between the two geminals when s = 0. The score is '
    'dominated by the error of the total electronic energy, a fixed linear '
    "contraction of the blocks with the molecule's two-electron integrals. "
    'params[0..7] are fitted automatically. Guard divisions and roots '
    '(e.g. np.sqrt(np.maximum(a * b, 0.0))).'
)

NOF_INTER_PHYSICS_SYSTEM_PROMPT = (
    "You will be shown Python code ending with an incomplete function that maps four "
    "numpy arrays (a, b, c, s) and a parameter vector params to a tuple of three "
    "output arrays.\n\n"
    "The physical setting: a and b are natural orbital occupation numbers per spin, "
    "both in [0, 1] with a >= b. The three outputs are the J, K and L blocks of the "
    "two-particle cumulant for that pair of orbitals. s = 1 when the two orbitals "
    "belong to the same electron pair and s = 0 when they belong to different ones; "
    "on the s = 0 rows c is the share of exchange that runs between the two pairs "
    "rather than inside them. The total electronic energy is a fixed linear "
    "contraction of these blocks with the two-electron integrals of the molecule, so "
    "the energy error is NOT a uniform average of the block errors.\n\n"
    "YOUR OBJECTIVE IS THE ENERGY ERROR. A known reference functional reaches an "
    "energy error of {baseline:.4g} on this system. Getting below that number is the "
    "goal. That reference predicts the s = 1 rows well and predicts exactly zero on "
    "every s = 0 row, so all of its remaining error lives in the correlation between "
    "different electron pairs. The s = 0 targets are far smaller than the s = 1 ones "
    "and are concentrated on a minority of pairs: most are near zero and a few are "
    "large. A term that is nonzero everywhere will not help.\n\n"
    "The reconstructed two-particle density matrix must stay positive semidefinite. "
    "{gate}\n\n"
    "Each earlier version has a docstring with its results: the score, the relative "
    "error of each block, the energy error with the reference value beside it, the "
    "inequality penalty, and the fitted value of every parameter it uses.\n\n"
    "How params work:\n"
    "- params[0] to params[7] are eight free constants, fitted automatically to "
    "minimise the score. Write the shape of the function; all numeric coefficients "
    "must come from params.\n"
    "- A parameter can appear anywhere, including as an exponent.\n"
    "- Each index is one independent constant. Reusing an index in two terms forces "
    "them to share one value.\n"
    "- Only params[0] to params[7] exist.\n\n"
    "First write a short diagnosis in plain prose, 2-4 sentences: where the energy "
    "error is coming from, what the fitted parameters of the earlier versions "
    "suggest, and the single change you will make to lower the energy.\n\n"
    "Then give the function body in one ```python block that starts at the beginning "
    "of a line, not indented and not inside a list. Write only executable statements "
    "and a return: no def line, docstring, or comments.\n\n"
    "Rules for the code:\n"
    "- Return a tuple of exactly three arrays, each the same shape as a.\n"
    "- Use np (numpy) operations only.\n"
    "- Guard divisions and roots, e.g. np.sqrt(np.maximum(a * b, 0.0)).\n\n"
    "Hints about the search space, not the answer:\n"
    "- The s = 1 and s = 0 rows need not share a functional form.\n"
    "- Fractional powers are worth trying, not only polynomials."
    "Four facts about this data, measured rather than assumed:\n- Block error and energy error are different objectives. Reproducing the three blocks exactly gives an energy error of {exact:.4g}, while the reference functional PNOF5 reaches {baseline:.4g} on this system. Driving the block errors down is therefore not by itself evidence of progress.\n- Within a fitted pair the two occupations very nearly sum to one: |1 - (a + b)| stays below {closure:.2g} everywhere in this data. That small deviation is where the reference functional's error originates.\n- The error is not spread evenly. {short:.0%} of the reference's total deviation comes from rows where the two occupations are far apart, mean a - b of {gap:.3g}. Where they are close, mean a - b of {gap_cold:.3g}, the reference is already accurate. A term that is large at a = b therefore acts where it is least needed; a correction scaling with a - b acts where the error is.\n- The third output is a magnitude. Its physical sign is a property of the wavefunction, is removed from the target before fitting and restored during reconstruction, so return a non-negative magnitude and do not try to produce sign structure."
)


NOF_CLASSES_PROMPT_DOCSTRING = (
    'Vectorized function of seven arrays returning ONE array of the same shape. '
    'a, b, c, d are natural orbital occupations in [0, 1] for the four indices of a '
    '2-RDM element. t3, t4 and tP '
    'are indicators that are 1 on the rows of one class and 0 elsewhere. Scored by '
    'the relative error of each class plus the error of a hidden linear total; '
    'params[0..4] are fitted automatically. Returning zeros reproduces the baseline. '
    'Guard divisions and roots (e.g. np.sqrt(np.maximum(a * b, 0.0))).'
)

NOF_CLASSES_SYSTEM_PROMPT = (
    "You will be shown Python code ending with an incomplete function that maps "
    "seven numpy arrays and a parameter vector params to ONE output array.\n\n"
    "The physical setting: each row is one element of the two-particle reduced "
    "density matrix, for a quadruple of natural orbitals. a, b, c, d are the "
    "occupation numbers per spin of those four orbitals, in [0, 1], and are the "
    "only quantities you are given. The rows come from three classes and "
    "t3, t4, tP are indicators that are 1 on the rows of their class and 0 "
    "elsewhere, so a natural shape is t3 * (...) + t4 * (...) + tP * (...).\n\n"
    "- t3 rows: the element has three distinct orbital indices.\n"
    "- t4 rows: four distinct orbital indices.\n"
    "- tP rows: one index appears three times and another once.\n\n"
    "A reference functional sets every one of these elements to zero. Returning "
    "zeros therefore reproduces it exactly and scores a relative error of 1.0 on "
    "each class and 1.0 on the energy. Every one of these elements is small; the "
    "task is to find the shape that makes them nonzero in the right places.\n\n"
    "Each earlier version has a docstring with its results: the score, the relative "
    "error of each class, the energy error, and the fitted value of every parameter "
    "it uses.\n\n"
    "How params work:\n"
    "- params[0] to params[4] are five free constants, fitted automatically to "
    "minimise the score. Write the shape of the function; all numeric coefficients "
    "must come from params.\n"
    "- A parameter can appear anywhere, including as an exponent.\n"
    "- Each index is one independent constant.\n"
    "- Only params[0] to params[4] exist.\n\n"
    "First write a short diagnosis in plain prose, 2-4 sentences: which class has "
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
    "- The three classes need not share a functional form.\n"
    "- Fractional powers of the occupations are worth trying, not only polynomials."
)


NOF_BEYOND_PROMPT_DOCSTRING = (
    'Vectorized function of arrays a, b, c, d in [0, 1], real arrays u, v, w, a flag '
    's that is 1 when the two orbitals share a geminal and 0 when they do not, and '
    'four indicator arrays tJ, tK, tL, tQ that are 1 on the rows of one channel and '
    '0 elsewhere. Return ONE array of the same shape. Scored by the relative error '
    'of each channel plus the error of a hidden linear total over all rows of a '
    'sample; params[0..4] are fitted automatically. On tJ, tK and tL rows only a, b '
    'and c are set and the targets vanish as a*b goes to zero; c is 0 when s = 1 and '
    'is the share of exchange running between the two geminals when s = 0. On tQ '
    'rows all of a, b, c, d, u, v, w are set and u, v, w may be NEGATIVE, so a '
    'fractional power of them is undefined and discards the candidate; use them '
    'linearly or multiply them by a power of the occupations. Fractional powers of '
    'the occupations are worth trying. Guard divisions and roots (e.g. '
    'np.sqrt(np.maximum(a * b, 0.0))).'
)

NOF_BEYOND_SYSTEM_PROMPT = (
    "You will be shown Python code ending with an incomplete function that maps "
    "twelve numpy arrays and a parameter vector params to ONE output array. The "
    "rows come from four different channels; tJ, tK, tL and tQ are indicators that "
    "are 1 on the rows of their channel and 0 on every other row, so a natural "
    "shape is tJ * (...) + tK * (...) + tL * (...) + tQ * (...).\n\n"
    "What each channel sees:\n"
    "- tJ, tK, tL rows: a and b are set, both in [0, 1] with a >= b, and d, u, v, w "
    "are zero. s is 1 when the two orbitals share a geminal and 0 when they sit in "
    "different ones; c is 0 for s = 1 and is the share of exchange running between "
    "the two geminals, in [0, 1], for s = 0. The same three targets are scored "
    "separately for s = 1 and s = 0, so the two regimes may need different laws. "
    "These targets vanish as a*b goes to zero.\n"
    "- tQ rows: s is 0, a, b, c, d are four occupations in [0, 1] and u, v, w are real "
    "quantities of the same row, any of which may be NEGATIVE. This target "
    "vanishes as a*b*c*d goes to zero.\n\n"
    "Because u, v and w may be negative, a fractional power of them is undefined "
    "and the whole candidate is discarded. Use them linearly, or multiply them "
    "by a power of the occupations; never write u ** params[k], "
    "np.power(v, params[k]) or np.sqrt(w).\n\n"
    "Each earlier version has a docstring with its results: the score (higher is "
    "better, 0 is perfect), the relative error of each of the four channels, the "
    "error of the total, and the fitted value of every parameter it uses.\n\n"
    "How params work:\n"
    "- params[0] to params[4] are five free constants, fitted automatically to "
    "minimise the error. Write the shape of the function; all numeric coefficients "
    "must come from params.\n"
    "- A parameter can appear anywhere, including as an exponent.\n"
    "- Each index is one independent constant. Reusing an index in two terms forces "
    "them to share one value; use different indices for terms that should vary "
    "independently.\n"
    "- Only params[0] to params[4] exist. Writing params[5] or beyond raises "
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
    "- The channels need not share a functional form, and the s = 1 and s = 0 "
    "rows of J, K and L need not either.\n"
    "- Fractional powers of the occupations a, b, c, d are worth trying, not "
    "only polynomials; u, v and w stay linear."
)

NOF_INTER_AB_PROMPT_DOCSTRING = (
    'Vectorized function of arrays a, b in [0, 1] with a >= b, c in [0, 1] and '
    's in {0, 1} returning a tuple of three arrays of the same shape. s = 1 means the '
    'two orbitals share a geminal and s = 0 means they do not; c is 0 when s = 1 and is '
    'the share of exchange between the two geminals when s = 0. Both kinds of row are '
    'scored by relative error against their own hidden targets, separately, and the '
    's = 0 targets are far smaller than the s = 1 ones. All rows also enter a hidden '
    'linear total and an inequality penalty. params[0..7] are fitted automatically. All '
    'targets vanish as a*b goes to zero. Fractional powers are worth trying. Guard '
    'divisions and roots (e.g. np.sqrt(np.maximum(a * b, 0.0))).'
)

NOF_INTER_AB_SYSTEM_PROMPT = (
    'You will be shown Python code ending with an incomplete function that maps four numpy arrays (a, b, c, s) and a parameter vector params to a tuple of three output arrays. s is 1 when the two orbitals share a geminal and 0 when they sit in different ones, and c is 0 on the s = 1 rows and is the share of exchange running between the two geminals, in [0, 1], on the s = 0 rows. Both kinds of row have their own hidden targets and are scored separately, so the two regimes may need different laws; the s = 0 targets are far smaller than the s = 1 ones. All rows are also combined by a fixed hidden linear rule into one total, compared with its hidden reference. Each earlier version has a docstring with its results: the score (higher is better, 0 is perfect), the relative error of each of the three outputs on the s = 1 rows, the relative error of the totals, an inequality penalty, and the fitted value of every parameter it uses. When the rows come from several datasets the errors are listed per dataset, and one set of params must fit every dataset at once.\n'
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
    '- a and b are arrays in [0, 1] with a >= b on every row, c is in [0, 1] and s is an array of 0 and 1; return a tuple of exactly three arrays, each the same shape as a.\n'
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


NOF_PHYSICS_GATE_HARD = (
    "Candidates that violate this are rejected outright and the rejection is "
    "stated in the feedback."
)

NOF_PHYSICS_GATE_SOFT = (
    "Violating this does not reject a candidate in this run; the violation is "
    "reported in the feedback and the score is kept. Treat it as a defect to "
    "remove, since a reconstruction outside the physical region can reach a low "
    "energy without describing any real state."
)


def _prompt_facts(data):
    feats = np.asarray(data['features'], dtype=np.float64)
    tg = np.asarray(data['targets'], dtype=np.float64)
    jkl = np.asarray(data['jkl_int'], dtype=np.float64)
    sgn = np.asarray(data['sign'], dtype=np.float64)
    geo = np.asarray(data['geo'], dtype=np.int64)
    e0 = np.asarray(data['e_base'], dtype=np.float64)
    ef = np.asarray(data['e_fci'], dtype=np.float64)
    keep = (feats[:, 3] > 0.5) if feats.shape[1] > 3 else np.ones(len(feats), bool)
    w = 2.0 * (tg[:, 0] * jkl[:, 0] + tg[:, 1] * jkl[:, 1]
               + tg[:, 2] * sgn * jkl[:, 2]) * keep
    e = e0 + np.bincount(geo, weights=w, minlength=len(e0))
    scale = float(np.mean(np.abs(e0 - ef)))
    exact = float(np.mean(np.abs(e - ef))) / scale if scale > 0 else float('nan')
    closure = float(np.max(np.abs(1.0 - (feats[keep, 0] + feats[keep, 1]))))
    ab = np.maximum(feats[:, 0] * feats[:, 1], 0.0)
    pn = np.column_stack([-2.0 * ab, ab, np.sqrt(ab)]) * keep[:, None]
    wp = 2.0 * (pn[:, 0] * jkl[:, 0] + pn[:, 1] * jkl[:, 1] + pn[:, 2] * sgn * jkl[:, 2])
    dp = np.abs(e0 + np.bincount(geo, weights=wp, minlength=len(e0)) - ef)
    half = len(dp) // 2
    short = float(dp[:half].sum() / dp.sum()) if dp.sum() > 0 else float('nan')
    hot = keep & (geo < half)
    cold = keep & (geo >= half)
    gap = float(np.mean(feats[hot, 0] - feats[hot, 1])) if hot.any() else float('nan')
    gap_cold = float(np.mean(feats[cold, 0] - feats[cold, 1])) if cold.any() else float('nan')
    return exact, closure, short, gap, gap_cold


def _pnof5_energy_error(data):
    if 'jkl_int' not in data:
        return float('nan')
    feats = np.asarray(data['features'], dtype=np.float64)
    ab = np.maximum(feats[:, 0] * feats[:, 1], 0.0)
    pred = np.column_stack([-2.0 * ab, ab, np.sqrt(ab)])
    if feats.shape[1] > 3:
        pred = pred * (feats[:, 3] > 0.5)[:, None]
    jkl = np.asarray(data['jkl_int'], dtype=np.float64)
    sgn = np.asarray(data['sign'], dtype=np.float64)
    e0 = np.asarray(data['e_base'], dtype=np.float64)
    ef = np.asarray(data['e_fci'], dtype=np.float64)
    w = 2.0 * (pred[:, 0] * jkl[:, 0] + pred[:, 1] * jkl[:, 1]
               + pred[:, 2] * sgn * jkl[:, 2])
    e = e0 + np.bincount(np.asarray(data['geo'], dtype=np.int64), weights=w,
                         minlength=len(e0))
    scale = float(np.mean(np.abs(e0 - ef)))
    return float(np.mean(np.abs(e - ef))) / scale if scale > 0 else float('nan')


def _pnof5_reference_error(molecules, basis, r_range, n_geom, rmin, rmax,
                           live_tol, method, doci_orbitals, use_mom, calc_dir):
    try:
        ref = [nof_data.precompute_nof_reference(
            molecule=m, basis=basis, r_range=r_range, n_geom=n_geom,
            rmin=rmin, rmax=rmax, live_tol=live_tol, method=method,
            doci_orbitals=doci_orbitals, use_mom=use_mom, calc_dir=calc_dir)
            for m in molecules]
        return _pnof5_energy_error(nof_data.stack_systems(ref))
    except Exception:
        return float('nan')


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
    prompt_set: str = 'default',
    energy_weight: float = 0.0,
    optimizer: str = 'Powell',
    full_d: bool = False,
    no_thinking: bool = False,
    soft_d: bool = False,
    psd_polish: bool = False,
    residual: bool = False,
    energy_gate: bool = False,
    no_pairing: bool = False,
    penalty_loss: bool = False,
    validity: bool = False,
    validity_basis: str = '',
    validity_geoms: str = '',
    validity_margin: float = 0.1,
    validity_frozen: bool = False,
    trace_tol: float | None = 1e-4,
    mag_eps: float | None = None,
    target_floor: float | None = None,
    d_tol: float | None = None,
    timeout_seconds: int = 120,
    inter: bool = False,
    quad: bool = False,
    quad_base: str = 'fci',
    beyond: bool = False,
    classes: bool = False,
) -> None:
    molecules = molecules or [nof_data.DEFAULT_MOLECULE]
    if save_dir is None:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        mode = ('_beyondjkl' if beyond else '_quad' if quad else
                '_inter' if inter else '')
        save_dir = os.path.join('nof_results',
                                f"{'+'.join(molecules)}_{basis}_{seed_set}{mode}_{stamp}")

    spec_name = ('nof_spec_classes.py' if classes else
                 'nof_spec_beyond.py' if beyond else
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
        quad_base=quad_base, beyond=beyond, no_pairing=no_pairing,
        target_floor=target_floor,
        classes=classes) for molecule in molecules]
    data = nof_data.stack_systems(systems)
    data['energy_w'] = energy_weight
    data['optimizer'] = optimizer
    data['full_d'] = full_d
    data['soft_d'] = soft_d
    data['psd_polish'] = psd_polish
    data['residual'] = residual
    data['energy_gate'] = energy_gate
    data['validity'] = validity
    data['no_pairing'] = no_pairing
    data['penalty_loss'] = penalty_loss
    data['validity_basis'] = validity_basis
    data['validity_molecule'] = molecules[0]
    if validity:
        import numpy as _np
        from cordel import pynof_check
        vbasis = validity_basis or basis
        if molecules[0] not in pynof_check.molecules():
            raise ValueError(
                '--nof-validity does not know %r; known molecules: %s'
                % (molecules[0], ', '.join(pynof_check.molecules())))
        rv = [float(x) for x in systems[0]['r_values']]
        ev = [float(x) for x in systems[0]['e_fci']]
        if validity_geoms:
            want = [float(x) for x in validity_geoms.split(',')]
            keep = [int(_np.argmin(_np.abs(_np.asarray(rv) - w))) for w in want]
            rv = [rv[i] for i in keep]
            ev = [ev[i] for i in keep]
        data['validity_r_values'] = rv
        data['validity_e_ref'] = ev
        data['validity_basis'] = vbasis
        data['validity_margin'] = validity_margin
        data['validity_frozen'] = validity_frozen
        p5 = pynof_check.reference_curve_isolated(molecules[0], vbasis, rv,
                                                  ipnof=5,
                                                  frozen=validity_frozen)
        p5_err = pynof_check.curve_error(p5, ev)
        data['validity_p5_err'] = None if p5_err != p5_err else p5_err
        n_bad = int(_np.sum(~_np.isfinite(_np.asarray(p5, dtype=float))))
        print('  validity: %s/%s, %d geometries R = [%.2f, %.2f], %s orbitals, '
              'reference = %s' % (molecules[0], vbasis, len(rv), min(rv), max(rv),
                                  'frozen' if validity_frozen else 'optimized',
                                  method.upper()))
        print('    PNOF5 baseline |E-E_%s| = %s mHa%s; collapse floor %.2f Ha'
              % (method.upper(),
                 '%.1f' % (1e3 * p5_err) if p5_err == p5_err else 'n/a',
                 '' if not n_bad else ' (%d geometries failed)' % n_bad,
                 validity_margin))
    data['mag_eps'] = mag_eps
    data['d_tol'] = d_tol
    data['trace_tol'] = trace_tol
    inputs = [(data,)]
    config = config_lib.Config()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, 'nof_settings.json'), 'w') as f:
            json.dump({'seed_set': seed_set, 'energy_w': energy_weight,
                       'optimizer': optimizer,
                       'full_d': full_d, 'soft_d': soft_d,
                       'psd_polish': psd_polish, 'residual': residual,
                       'energy_gate': energy_gate, 'no_pairing': no_pairing,
                       'penalty_loss': penalty_loss, 'validity': validity,
                       'validity_basis': validity_basis,
                       'validity_frozen': validity_frozen, 'mag_eps': mag_eps, 'target_floor': target_floor, 'd_tol': d_tol,
                       'systems': [{
                'molecule': s['molecule'],
                'basis': basis,
                'r_range': list(r_range),
                'n_geom': n_geom,
                'rmin': rmin,
                'rmax': rmax,
                'live_tol': live_tol,
                'target_floor': target_floor,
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

    sys_prompt = (NOF_CLASSES_SYSTEM_PROMPT if classes else
                  NOF_BEYOND_SYSTEM_PROMPT if beyond else
                  NOF_QUAD_SYSTEM_PROMPT if quad else
                  (NOF_INTER_PHYSICS_SYSTEM_PROMPT.format(
                      baseline=_pnof5_reference_error(
                          molecules, basis, r_range, n_geom, rmin, rmax,
                          live_tol, method, doci_orbitals, use_mom, calc_dir),
                      gate=(NOF_PHYSICS_GATE_SOFT if (soft_d or penalty_loss) else NOF_PHYSICS_GATE_HARD),
                      **dict(zip(('exact', 'closure', 'short', 'gap', 'gap_cold'),
                                _prompt_facts(data))))
                   if prompt_set == 'physics' else NOF_INTER_AB_SYSTEM_PROMPT)
                  if inter else
                  NOF_API_SYSTEM_PROMPT if prompt_set == 'api' else
                  NOF_AB_PHYSICS_SYSTEM_PROMPT.format(
                      baseline=_pnof5_reference_error(
                          molecules, basis, r_range, n_geom, rmin, rmax,
                          live_tol, method, doci_orbitals, use_mom, calc_dir),
                      gate=(NOF_PHYSICS_GATE_SOFT if (soft_d or penalty_loss) else NOF_PHYSICS_GATE_HARD),
                      **dict(zip(('exact', 'closure', 'short', 'gap', 'gap_cold'),
                                _prompt_facts(data))))
                  if prompt_set == 'physics' else
                  NOF_AB_SYSTEM_PROMPT)
    doc_prompt = (NOF_CLASSES_PROMPT_DOCSTRING if classes else
                  NOF_BEYOND_PROMPT_DOCSTRING if beyond else
                  NOF_QUAD_PROMPT_DOCSTRING if quad else
                  (NOF_INTER_PHYSICS_PROMPT_DOCSTRING if prompt_set == 'physics'
                   else NOF_INTER_AB_PROMPT_DOCSTRING) if inter else
                  NOF_API_PROMPT_DOCSTRING if prompt_set == 'api' else
                  NOF_AB_PHYSICS_PROMPT_DOCSTRING if prompt_set == 'physics' else
                  NOF_AB_PROMPT_DOCSTRING)
    if residual and not (beyond or quad or inter):
        sys_prompt = sys_prompt + NOF_RESIDUAL_NOTE
        doc_prompt = doc_prompt + NOF_RESIDUAL_DOC
    if penalty_loss and prompt_set == 'default' and not (beyond or quad or inter):
        sys_prompt = (sys_prompt.replace('an inequality penalty', 'the four terms of the score')
                      + NOF_PENALTY_NOTE)
        doc_prompt = doc_prompt.replace('plus an inequality penalty', 'plus three penalties')
    if prompt_set == 'api' and not (beyond or quad or inter):
        gate = NOF_API_GATE_SOFT if (soft_d or penalty_loss) else NOF_API_GATE_HARD
        if energy_weight > 0.0:
            gate = gate + NOF_API_ENERGY
        sys_prompt = sys_prompt.replace(NOF_API_GATE_HARD, gate)
        if soft_d or penalty_loss:
            doc_prompt = doc_prompt.replace(NOF_API_DOC_GATE,
                                            NOF_API_DOC_GATE_SOFT)
        if energy_weight > 0.0:
            doc_prompt = doc_prompt.replace(
                NOF_API_DOC_SCORE, NOF_API_DOC_SCORE + NOF_API_DOC_ENERGY)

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
        seeds=(NOF_RESIDUAL_SEEDS if residual else
               NOF_INTER_SEEDS if inter and seed_set == 'strong' else
               NOF_SEED_SETS[seed_set]),
        prompt_docstring=doc_prompt,
        system_prompt=sys_prompt,
        no_thinking=no_thinking,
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
        description='CORDEL — LLM-guided search for natural orbital functionals')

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
    parser.add_argument('--no-thinking', action='store_true',
                        help='disable the reasoning block for thinking models via the '
                             'chat template (vllm, default: thinking on)')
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
    parser.add_argument('--nof-classes', action='store_true',
                        help='fit the 2-RDM element classes PNOF5 leaves at zero: three-distinct-index, four-distinct-index and pppq (nof, default: off)')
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
    parser.add_argument('--nof-prompt', choices=('default', 'api', 'physics'),
                        default='default',
                        help='prompt wording for the J/K/L search (nof, default: default; '
                             "'api' states the trace and positive-semidefinite conditions; "
                             "'physics' names the physics and the energy baseline to beat)")
    parser.add_argument('--nof-d-tol', type=float, default=None,
                        help='tolerance on the most negative eigenvalue of D before a candidate is rejected (nof, default: max(1e-6, 1e-3 x the reference floor))')
    parser.add_argument('--nof-soft-d', action='store_true',
                        help='keep D as a penalty only; do not reject a candidate whose D is not positive semidefinite (nof, default: off = hard reject)')
    parser.add_argument('--nof-psd-polish', action='store_true',
                        help='run the extra D-positivity polish pass after the fit (nof, default: off, as in the published runs)')
    parser.add_argument('--nof-residual', action='store_true',
                        help='search a correction added to the PNOF5 baseline (-2ab, ab, sqrt(ab)) instead of the blocks themselves (nof, default: off)')
    parser.add_argument('--nof-energy-gate', action='store_true',
                        help='reject any candidate whose energy error is above the PNOF5 baseline (nof, default: off)')
    parser.add_argument('--nof-penalty-loss', action='store_true',
                        help='penalize trace, 2x2 D and energy above PNOF5 in the loss and score instead of rejecting (nof, default: off)')
    parser.add_argument('--nof-no-pairing', action='store_true',
                        help='put every orbital in one subspace instead of the mutual-information pairing, so every orbital pair becomes a learned row (nof, default: off)')
    parser.add_argument('--nof-weight-by-magnitude', type=float, default=None,
                        metavar='EPS', dest='nof_mag_eps',
                        help='weight each row by |target| + EPS*mean|target| instead of counting rows equally (nof, default: off; 0.1 keeps the near-zero rows from dominating without reproducing the pairing)')
    parser.add_argument('--nof-target-floor', type=float, default=None, metavar='T',
                        help='drop rows whose largest |target| is below T and hold them at zero cumulant, selecting the learned pairs by magnitude instead of by the pairing (nof, default: off; 0.1 is contamination-free for N2)')
    parser.add_argument('--nof-validity', action='store_true',
                        help='score candidates by mean |E_opt - E_exact| over the '
                             'scan geometries, running each through PyNOF with '
                             'optimized orbitals (nof, default: off)')
    parser.add_argument('--nof-validity-basis', default='',
                        help='basis for the PyNOF validity check (nof, default: the '
                             'search basis)')
    parser.add_argument('--nof-validity-geoms', default='',
                        help='comma-separated bond lengths to subset the validity '
                             'curve (nof, default: every geometry in the scan)')
    parser.add_argument('--nof-validity-margin', type=float, default=0.1,
                        help='reject when the optimised energy falls this far below '
                             'the exact energy at any geometry, in Ha; negative '
                             'disables (nof, default: 0.1)')
    parser.add_argument('--nof-validity-frozen', action='store_true',
                        help='hold the orbitals at the Hartree-Fock guess in the '
                             'PyNOF validity check instead of optimizing them '
                             '(nof, default: off)')
    parser.add_argument('--nof-trace-tol', type=float, default=1e-6,
                        help='reject when |Tr Gamma - N(N-1)| exceeds this at any geometry; '
                             'negative disables (nof, default: 1e-8)')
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

    if args.nof_no_pairing and (args.nof_quad or args.nof_beyond):
        parser.error('--nof-no-pairing leaves one subspace, which has no four-index keys; it cannot be combined with --nof-quad or --nof-beyond')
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
        prompt_set=args.nof_prompt,
        energy_weight=args.nof_energy_weight,
        optimizer=args.nof_optimizer,
        full_d=args.nof_full_d,
        no_thinking=args.no_thinking,
        soft_d=args.nof_soft_d,
        psd_polish=args.nof_psd_polish,
        residual=args.nof_residual,
        energy_gate=args.nof_energy_gate,
        no_pairing=args.nof_no_pairing,
        penalty_loss=args.nof_penalty_loss,
        validity=args.nof_validity,
        validity_basis=args.nof_validity_basis,
        validity_geoms=args.nof_validity_geoms,
        validity_margin=args.nof_validity_margin,
        validity_frozen=args.nof_validity_frozen,
        trace_tol=(None if args.nof_trace_tol < 0 else args.nof_trace_tol),
        mag_eps=args.nof_mag_eps,
        target_floor=args.nof_target_floor,
        d_tol=args.nof_d_tol,
        timeout_seconds=args.timeout,
        inter=args.nof_inter,
        quad=args.nof_quad,
        beyond=args.nof_beyond,
        classes=args.nof_classes,
        quad_base=args.nof_quad_base,
    )


if __name__ == '__main__':
    cli()
