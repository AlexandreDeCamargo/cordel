"""Analyse FunSearch results: recover optimal (epsilon, sigma) for each saved function.

For each function in ``best_functions.py`` this script re-runs the same
scipy.optimize step used during search and prints the best parameter values
alongside the functional form.

Usage:
    python analyze_results.py               # reads results/best_functions.py
    python analyze_results.py my_results    # reads my_results/best_functions.py
"""
import re
import sys

import numpy as np
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Must match lenard_jones_spec.py
# ---------------------------------------------------------------------------
_EPS_TARGET = 0.3
_SIG_TARGET = 0.5
_DISTANCES = np.linspace(0.45, 1.5, 50)
_TARGET_CURVE = 4.0 * _EPS_TARGET * (
    (_SIG_TARGET / _DISTANCES) ** 12 - (_SIG_TARGET / _DISTANCES) ** 6
)


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def find_params(
    potential_func,
    x0: tuple[float, float] = (1.0, 1.0),
) -> tuple[float, float, float]:
    """Find (epsilon, sigma) that minimise MSE against the target LJ curve.

    Returns:
        (epsilon_opt, sigma_opt, mse_at_optimum)
    """
    def mse(params: np.ndarray) -> float:
        eps, sig = float(params[0]), float(params[1])
        try:
            cand = np.array([potential_func(r, eps, sig) for r in _DISTANCES])
            if not np.all(np.isfinite(cand)):
                return 1e10
            return float(np.mean((cand - _TARGET_CURVE) ** 2))
        except Exception:
            return 1e10

    result = minimize(
        mse,
        x0=np.array(x0),
        method='Nelder-Mead',
        options={'maxiter': 2000, 'xatol': 1e-9, 'fatol': 1e-11},
    )
    return float(result.x[0]), float(result.x[1]), float(result.fun)


def load_functions(path: str) -> list[tuple[str, float, int]]:
    """Parse best_functions.py and return [(func_source, score, iteration), ...]."""
    with open(path) as f:
        source = f.read()

    # Match comment lines like:  # Rank 1  |  score: -0.000000  |  iteration: 3
    pattern = re.compile(
        r'^# Rank \d+\s+\|\s+score:\s*([+-]?\d+(?:\.\d+)?)\s+\|\s+iteration:\s*(\d+)',
        re.MULTILINE,
    )
    matches = list(pattern.finditer(source))
    functions = []
    for i, m in enumerate(matches):
        score = float(m.group(1))
        iteration = int(m.group(2))
        block_start = m.end()
        block_end = matches[i + 1].start() if i + 1 < len(matches) else len(source)
        func_source = source[block_start:block_end].strip()
        if func_source:
            functions.append((func_source, score, iteration))
    return functions


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(results_dir: str = 'results') -> None:
    best_path = f'{results_dir}/best_functions.py'
    print(f'Loading : {best_path}')
    print(f'Targets : epsilon = {_EPS_TARGET},  sigma = {_SIG_TARGET}\n')
    print('=' * 65)

    functions = load_functions(best_path)
    print(f'Found {len(functions)} function(s)\n')

    for rank, (func_source, funsearch_score, iteration) in enumerate(functions, 1):
        print(f'Rank {rank}  |  FunSearch score: {funsearch_score:+.6f}  |  iteration: {iteration}')

        # Execute the function in a sandboxed namespace.
        namespace: dict = {'np': np}
        try:
            exec(func_source, namespace)  # noqa: S102
        except Exception as e:
            print(f'  [Error loading function: {e}]\n')
            continue

        if 'potential' not in namespace:
            print('  [No `potential` function found in this block]\n')
            continue

        potential = namespace['potential']

        # Find optimal parameters.
        try:
            eps_opt, sig_opt, mse_val = find_params(potential)
            print(f'  Optimal epsilon : {eps_opt:.6f}  (target: {_EPS_TARGET})')
            print(f'  Optimal sigma   : {sig_opt:.6f}  (target: {_SIG_TARGET})')
            print(f'  MSE at optimum  : {mse_val:.4e}')
        except Exception as e:
            print(f'  [Optimisation failed: {e}]')

        # Show the return line for quick readability.
        for line in func_source.splitlines():
            if line.strip().startswith('return'):
                form = line.strip()
                if len(form) > 72:
                    form = form[:69] + '...'
                print(f'  Form            : {form}')
                break

        print()

    print('=' * 65)


if __name__ == '__main__':
    results_dir = sys.argv[1] if len(sys.argv) > 1 else 'results'
    main(results_dir)
