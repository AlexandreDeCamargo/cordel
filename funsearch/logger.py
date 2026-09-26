"""Progress logger: prints evaluations in real-time and saves results to disk."""
import json
import os
import time
from datetime import datetime


class ProgressLogger:
    """Logs every evaluated function to the terminal and optionally to disk.

    Terminal output (one block per evaluation):

        [ 3 | 12.4s] score=-0.000000  *** NEW BEST ***
                     return 4 * epsilon * ((sigma / r)**12 - (sigma / r)**6)

    Disk output (inside `save_dir/run_<timestamp>/`):
        config.json         — run configuration (LLM, backend, params, etc.)
        evaluations.jsonl   — one JSON record per line, appended in real-time
        best_functions.py   — top-k functions, rewritten after every evaluation

    Each run gets its own timestamped subdirectory so multiple runs never
    overwrite each other.
    """

    def __init__(
        self,
        save_dir: str | None = None,
        top_k: int = 10,
        run_config: dict | None = None,
    ) -> None:
        """
        Args:
            save_dir: Base directory for output.  A timestamped subdirectory
                      is created under it for each run.  Pass None to skip saving.
            top_k: How many top functions to keep in best_functions.py.
            run_config: Dict of run parameters (LLM model, backend, etc.)
                        saved as config.json.
        """
        self._top_k = top_k
        self._iteration = 0
        self._best_score = -float('inf')
        self._all_results: list[tuple[float, str, int]] = []  # (score, func_str, iter)
        self._start_time = time.time()
        self._stamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        if save_dir:
            self._save_dir = save_dir
            os.makedirs(save_dir, exist_ok=True)
            self._log_path = os.path.join(save_dir, f'evaluations_{self._stamp}.jsonl')
            self._summary_path = os.path.join(save_dir, f'best_functions_{self._stamp}.py')
            with open(self._summary_path, 'w') as f:
                f.write(f'# FunSearch — started {self._stamp}\n\n')

            # Save run configuration
            if run_config:
                config_path = os.path.join(self._save_dir, 'config.json')
                with open(config_path, 'w') as f:
                    json.dump(run_config, f, indent=2)

            print(f'Results will be saved to: {os.path.abspath(self._save_dir)}/')
        else:
            self._save_dir = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log(self, func_str: str, score: float, metadata: dict | None = None,
            island_id: int | None = None) -> None:
        """Called once per successfully evaluated function.

        Args:
            func_str: Full function string (def line + docstring + body) as
                      returned by ``str(Function)``.  Contains the correct
                      signature for this spec.
            score:    Scalar score for this function.
            metadata: Optional dict with extra info (e.g. params_opt).
        """
        self._iteration += 1
        elapsed = time.time() - self._start_time
        is_new_best = score > self._best_score
        if is_new_best:
            self._best_score = score

        params_opt = (metadata or {}).get('params_opt')
        self._all_results.append((score, func_str, self._iteration, params_opt))

        # Extract body lines for compact terminal output.
        body = self._extract_body(func_str)
        self._print(body, score, elapsed, is_new_best)

        if self._save_dir is not None:
            self._append_jsonl(func_str, body, score, elapsed, is_new_best,
                               params_opt, island_id)
            self._write_summary()

    @property
    def best_score(self) -> float:
        return self._best_score

    @property
    def iteration(self) -> int:
        return self._iteration

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_body(func_str: str) -> str:
        """Return only the code lines, stripping the def line and any docstring."""
        lines = func_str.splitlines()
        # Skip the def line.
        start = next(
            (i + 1 for i, ln in enumerate(lines) if ln.strip().startswith('def ')), 0
        )
        lines = lines[start:]
        # Skip an optional leading docstring (single- or multi-line).
        if lines:
            s = lines[0].strip()
            for q in ('"""', "'''"):
                if s.startswith(q):
                    if s.count(q) >= 2 and len(s) > len(q):
                        lines = lines[1:]  # single-line: """..."""
                    else:
                        lines = lines[1:]
                        while lines and q not in lines[0]:
                            lines = lines[1:]
                        if lines:
                            lines = lines[1:]
                    break
        return '\n'.join(ln for ln in lines if ln.strip())

    def _print(self, body: str, score: float, elapsed: float, is_new_best: bool) -> None:
        tag = '  *** NEW BEST ***' if is_new_best else ''
        header = f'[{self._iteration:4d} | {elapsed:6.1f}s]  score={score:+.6f}{tag}'
        indent = ' ' * 27
        body_display = ('\n' + indent).join(body.strip().splitlines())
        print(f'{header}\n{indent}{body_display}\n')

    def _append_jsonl(
        self,
        func_str: str,
        body: str,
        score: float,
        elapsed: float,
        is_new_best: bool,
        params_opt: list | None = None,
        island_id: int | None = None,
    ) -> None:
        entry = {
            'iteration': self._iteration,
            'score': score,
            'body': body.strip(),
            'func_str': func_str.strip(),
            'is_new_best': is_new_best,
            'island_id': island_id,
            'elapsed_s': round(elapsed, 2),
            'timestamp': round(time.time(), 3),
            'params_opt': params_opt,
        }
        with open(self._log_path, 'a') as f:
            f.write(json.dumps(entry) + '\n')

    def _write_summary(self) -> None:
        """Rewrite best_functions.py with the current top-k results."""
        top = sorted(self._all_results, key=lambda x: x[0], reverse=True)[:self._top_k]
        with open(self._summary_path, 'w') as f:
            f.write(
                f'# FunSearch best functions\n'
                f'# Updated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
                f'  |  evaluations: {self._iteration}'
                f'  |  best score: {self._best_score:+.6f}\n\n'
                f'import numpy as np\n\n\n'
            )
            for rank, (score, func_str, it, params_opt) in enumerate(top, 1):
                f.write(f'# Rank {rank}  |  score: {score:+.6f}  |  iteration: {it}\n')
                if params_opt is not None:
                    p_str = ', '.join(f'{v:.8g}' for v in params_opt)
                    f.write(f'# params_opt = [{p_str}]\n')
                f.write(func_str.strip())
                f.write('\n\n\n')
