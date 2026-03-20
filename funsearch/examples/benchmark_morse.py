#!/usr/bin/env python3
"""Benchmark: can FunSearch recover the Morse potential?

Each trial draws a random (e, a, r_e) triple from Gaussian priors,
generates a target curve from the true Morse formula, then runs an
independent FunSearch experiment to see how well it recovers the form.

Three reference points per trial
---------------------------------
  Oracle    – true Morse formula with optimised params  (ceiling)
  Baseline  – best score from N random (e,a,r_e) draws  (floor)
  Seed      – seed harmonic body with optimised params  (where we start)
  FunSearch – best score the evolutionary search found

Recovery % = (FunSearch - Baseline) / (Oracle - Baseline) × 100
  100 %  → FunSearch discovered the exact Morse functional form
    0 %  → no better than random parameter guessing

Usage
-----
  python benchmark_morse.py \\
      --backend ollama --model codellama \\
      --n-trials 5 --max-samples 100

  python benchmark_morse.py \\
      --backend vllm --model /path/to/qwen-32b \\
      --n-trials 5 --max-samples 50 --max-model-len 4096
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# True Morse potential and parameter sampling
# ---------------------------------------------------------------------------

def _morse(r: np.ndarray, e: float, a: float, r_e: float) -> np.ndarray:
    return e * (1.0 - np.exp(-a * (r - r_e))) ** 2 - e


def _sample_params(rng: np.random.Generator) -> tuple[float, float, float]:
    """Draw one (e, a, r_e) from Gaussian priors within physical bounds."""
    e   = float(np.clip(rng.normal(0.5, 0.3), 0.1, 2.0))
    a   = float(np.clip(rng.normal(1.5, 0.5), 0.5, 5.0))
    r_e = float(np.clip(rng.normal(1.2, 0.3), 0.5, 2.5))
    return e, a, r_e

def _fit_score(fn, distances, target, x0):
    """Fit `fn(r, *params)` to `target` via Nelder-Mead; return normalised score."""
    scale = float(np.max(np.abs(target)) + 1e-10)

    def mse(p):
        try:
            cand = fn(distances, *p)
            return float(np.mean((cand - target) ** 2)) if np.all(np.isfinite(cand)) else 1e10
        except Exception:
            return 1e10

    res = minimize(mse, x0=x0, method='Nelder-Mead',
                   options={'maxiter': 5000, 'xatol': 1e-8, 'fatol': 1e-12})
    cand = fn(distances, *res.x)
    mask = np.isfinite(cand)
    if not np.any(mask):
        return -float('inf')
    rmse = float(np.sqrt(np.mean((cand[mask] - target[mask]) ** 2)))
    return -rmse / scale


def oracle_score(distances, target, e_true, a_true, r_e_true) -> float:
    """Upper bound: true Morse form, with params optimised (not ground-truth)."""
    return _fit_score(_morse, distances, target, x0=[e_true, a_true, r_e_true])


def seed_score(distances, target) -> float:
    """Score of the seed body `e*(r-r_e)**2` with optimised params."""
    def _harmonic(r, e, a, r_e):
        return e * (r - r_e) ** 2

    return _fit_score(_harmonic, distances, target, x0=[0.5, 1.5, 1.2])


def random_baseline(distances, target, n_samples: int, rng) -> float:
    """Best score from `n_samples` random (e, a, r_e) draws — no LLM needed."""
    scale = float(np.max(np.abs(target)) + 1e-10)
    best = -np.inf
    for _ in range(n_samples):
        e, a, r_e = _sample_params(rng)
        cand = _morse(distances, e, a, r_e)
        if not np.all(np.isfinite(cand)):
            continue
        rmse = float(np.sqrt(np.mean((cand - target) ** 2)))
        best = max(best, -rmse / scale)
    return best

def run_trial(
    distances: np.ndarray,
    target: np.ndarray,
    spec: str,
    llm,
    config,
    max_samples: int,
    trial_idx: int,
    out_dir: str,
) -> float:
    """Run one independent FunSearch experiment; return database.best_score."""
    # Import here so the module can be imported without loading all of funsearch.
    import code_manipulation
    import evaluator as evaluator_lib
    import programs_database as db_lib
    import sampler as sampler_lib
    import logger as logger_lib
    from funsearch import _extract_function_names

    function_to_evolve, function_to_run = _extract_function_names(spec)
    template = code_manipulation.text_to_program(spec)

    trial_dir = os.path.join(out_dir, f'trial_{trial_idx:03d}')
    log = logger_lib.ProgressLogger(save_dir=trial_dir)

    database = db_lib.ProgramsDatabase(
        config.programs_database, template, function_to_evolve)

    evaluators = [
        evaluator_lib.Evaluator(
            database=database,
            template=template,
            function_to_evolve=function_to_evolve,
            function_to_run=function_to_run,
            inputs=[(distances, target)],
            timeout_seconds=30,
            on_register=log.log,
        )
        for _ in range(config.num_evaluators)
    ]

    # Evaluate the seed body first (same as the normal run_morse flow).
    initial_body = template.get_function(function_to_evolve).body
    evaluators[0].analyse(initial_body, island_id=None, version_generated=None)

    sampler = sampler_lib.Sampler(database, evaluators, llm, max_samples=max_samples)
    sampler.sample()

    return database.best_score


# ---------------------------------------------------------------------------
# Main benchmark loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Benchmark FunSearch on random Morse targets')

    parser.add_argument('--n-trials',      type=int,   default=5,
                        help='Independent FunSearch runs (default 5)')
    parser.add_argument('--max-samples',   type=int,   default=100,
                        help='LLM calls per trial (default 100)')
    parser.add_argument('--n-random',      type=int,   default=10_000,
                        help='Random param draws for baseline (default 10000)')
    parser.add_argument('--backend',       choices=['ollama', 'vllm'], default='ollama')
    parser.add_argument('--model',         default='codellama')
    parser.add_argument('--host',          default='http://localhost:11434')
    parser.add_argument('--temperature',   type=float, default=0.8)
    parser.add_argument('--max-tokens',    type=int,   default=256)
    parser.add_argument('--max-model-len', type=int,   default=4096)
    parser.add_argument('--tensor-parallel-size', type=int, default=1)
    parser.add_argument('--seed',          type=int,   default=42,
                        help='RNG seed for parameter sampling (default 42)')
    parser.add_argument('--out-dir',       default='benchmark_results',
                        help='Directory for per-trial logs and summary JSON')
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    distances = np.linspace(0.5, 3.5, 50)

    spec_path = os.path.join(os.path.dirname(__file__), 'morse_spec.py')
    with open(spec_path) as f:
        spec = f.read()

    import config as config_lib
    import sampler as sampler_lib
    config = config_lib.Config()

    # Build LLM once — loading a large model can take several minutes.
    print(f'Loading {args.backend} model: {args.model}')
    if args.backend == 'vllm':
        llm = sampler_lib.VLLMLLMClass(
            samples_per_prompt=config.samples_per_prompt,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_model_len=args.max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
        )
    else:
        llm = sampler_lib.CodeLlamaLLM(
            samples_per_prompt=config.samples_per_prompt,
            model=args.model,
            host=args.host,
            temperature=args.temperature,
            num_predict=args.max_tokens,
        )
    print('Model ready.\n')

    results = []

    for i in range(args.n_trials):
        e_t, a_t, r_e_t = _sample_params(rng)
        target = _morse(distances, e_t, a_t, r_e_t)

        print(f'{"=" * 60}')
        print(f'Trial {i + 1}/{args.n_trials}')
        print(f'  Ground truth  e={e_t:.4f}  a={a_t:.4f}  r_e={r_e_t:.4f}')

        ref_oracle   = oracle_score(distances, target, e_t, a_t, r_e_t)
        ref_seed     = seed_score(distances, target)
        ref_baseline = random_baseline(distances, target, args.n_random, rng)

        t0 = time.time()
        fs_score = run_trial(distances, target, spec, llm, config,
                             args.max_samples, i, args.out_dir)
        elapsed = time.time() - t0

        # Recovery: fraction of the gap between random baseline and oracle
        gap = ref_oracle - ref_baseline
        recovery = (fs_score - ref_baseline) / (gap + 1e-12) * 100 if gap > 0 else 0.0

        print(f'  Oracle        {ref_oracle:+.6f}  (true Morse + optimised params)')
        print(f'  Seed          {ref_seed:+.6f}  (harmonic seed + optimised params)')
        print(f'  Rand baseline {ref_baseline:+.6f}  ({args.n_random} random draws)')
        print(f'  FunSearch     {fs_score:+.6f}  ({args.max_samples} LLM calls, {elapsed:.0f}s)')
        print(f'  Recovery      {recovery:.1f}%  toward oracle')

        results.append({
            'trial':          i,
            'e_true':         e_t,
            'a_true':         a_t,
            're_true':        r_e_t,
            'oracle':         ref_oracle,
            'seed':           ref_seed,
            'random_baseline':ref_baseline,
            'funsearch':      fs_score,
            'recovery_pct':   float(recovery),
            'elapsed_s':      elapsed,
        })

    # ── summary ──────────────────────────────────────────────────────────────
    print(f'\n{"=" * 60}')
    print('BENCHMARK SUMMARY')
    arr = {k: np.array([r[k] for r in results])
           for k in ('oracle', 'seed', 'random_baseline', 'funsearch', 'recovery_pct')}
    for label, key in [
        ('Oracle        ', 'oracle'),
        ('Seed          ', 'seed'),
        ('Rand baseline ', 'random_baseline'),
        ('FunSearch     ', 'funsearch'),
        ('Recovery      ', 'recovery_pct'),
    ]:
        v = arr[key]
        unit = '%' if key == 'recovery_pct' else ''
        print(f'  {label}  mean={v.mean():+.4f}{unit}  std={v.std():.4f}{unit}  '
              f'min={v.min():+.4f}{unit}  max={v.max():+.4f}{unit}')

    out_path = os.path.join(args.out_dir, 'results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nFull results → {out_path}')
    print('Per-trial logs → ' + args.out_dir + '/trial_NNN/')


if __name__ == '__main__':
    main()
