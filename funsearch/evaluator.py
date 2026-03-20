"""Evaluator: compiles LLM-generated code and scores it."""
import ast
import copy
import multiprocessing
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from funsearch import code_manipulation
from funsearch import programs_database


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FunctionLineVisitor(ast.NodeVisitor):
    """Finds the last line number of a named function."""

    def __init__(self, target_function_name: str) -> None:
        self._target = target_function_name
        self._end_line: int | None = None

    def visit_FunctionDef(self, node: Any) -> None:
        if node.name == self._target:
            self._end_line = node.end_lineno
        self.generic_visit(node)

    @property
    def function_end_line(self) -> int:
        assert self._end_line is not None
        return self._end_line


def _trim_function_body(generated_code: str) -> str:
    """Extracts the body from LLM output, discarding anything after the function.

    Accepts both indented body lines and unindented code (auto-indents with 4
    spaces when no indentation is detected).  If the LLM included the `def`
    line, call _strip_def_header first.
    """
    if not generated_code:
        return ''

    # Auto-indent if the model returned bare (unindented) statements.
    lines = generated_code.splitlines()
    has_indent = any(
        line.startswith('    ') or line.startswith('\t')
        for line in lines if line.strip()
    )
    if not has_indent:
        generated_code = '\n'.join(
            ('    ' + line) if line.strip() else line
            for line in lines
        )

    code = f'def fake_function_header():\n{generated_code}'
    tree = None
    while tree is None:
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            # Trim from the offending line backwards until the code parses.
            lines = code.splitlines()
            if e.lineno is None or e.lineno <= 1:
                return ''
            code = '\n'.join(lines[:e.lineno - 1])
    if not code:
        return ''
    visitor = _FunctionLineVisitor('fake_function_header')
    visitor.visit(tree)
    body_lines = code.splitlines()[1:visitor.function_end_line]
    return '\n'.join(body_lines) + '\n\n'


def _strip_def_header(raw: str) -> str:
    """Remove the `def` line (if present) and any leading docstring.

    The template function already carries its own docstring, so anything the
    LLM adds at the top of the body would duplicate it.
    """
    lines = raw.split('\n')

    # 1. Skip the def line if the LLM echoed it.
    start = 0
    for i, line in enumerate(lines):
        if line.strip().startswith('def '):
            start = i + 1
            break
    lines = lines[start:]

    # 2. Skip a leading docstring (single- or multi-line triple-quoted string).
    if lines:
        first = lines[0].strip()
        for q in ('"""', "'''"):
            if first.startswith(q):
                if first.count(q) >= 2 and len(first) > len(q):
                    # Single-line docstring: """..."""
                    lines = lines[1:]
                else:
                    # Multi-line: skip until closing quotes.
                    lines = lines[1:]
                    while lines and q not in lines[0]:
                        lines = lines[1:]
                    if lines:
                        lines = lines[1:]
                break

    return '\n'.join(lines)


def _sample_to_program(
    generated_code: str,
    version_generated: int | None,
    template: code_manipulation.Program,
    function_to_evolve: str,
) -> tuple[code_manipulation.Function, str]:
    """Builds a full runnable program from the LLM-generated body."""
    # Remove `def` header if the LLM echoed it back.
    generated_code = _strip_def_header(generated_code)
    body = _trim_function_body(generated_code)

    # Rename any calls to the versioned ancestor back to the base name.
    if version_generated is not None:
        body = code_manipulation.rename_function_calls(
            body,
            f'{function_to_evolve}_v{version_generated}',
            function_to_evolve,
        )

    program = copy.deepcopy(template)
    evolved_function = program.get_function(function_to_evolve)
    evolved_function.body = body
    return evolved_function, str(program)


def _calls_ancestor(program: str, function_to_evolve: str) -> bool:
    """Returns True if the program calls any versioned ancestor function."""
    for name in code_manipulation.get_functions_called(program):
        if name.startswith(f'{function_to_evolve}_v'):
            return True
    return False


# ---------------------------------------------------------------------------
# Sandbox
# ---------------------------------------------------------------------------

class Sandbox:
    """Runs generated code safely in a subprocess with a timeout."""

    def run(
        self,
        program: str,
        function_to_run: str,
        function_to_evolve: str,
        inputs: Any,
        timeout_seconds: int,
    ) -> tuple[Any, bool, dict]:
        """Executes ``function_to_run(function_to_evolve, inputs)`` safely.

        Returns:
            (result, success, metadata) where result is the numeric score,
            success is True if execution completed without errors, and metadata
            is an optional dict returned by the spec's evaluate function —
            e.g. ``{'default_args': 'r: float, epsilon: float = 0.3, ...'}``
            which the Evaluator uses to update the stored function's signature.
        """
        if not program.strip() or function_to_run not in program:
            return None, False, {}

        result_queue: multiprocessing.Queue = multiprocessing.Queue()
        process = multiprocessing.Process(
            target=self._run_in_subprocess,
            args=(program, function_to_run, function_to_evolve, inputs, result_queue),
        )
        process.start()
        process.join(timeout=timeout_seconds)

        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
            return None, False, {}

        if not result_queue.empty():
            return result_queue.get_nowait()
        return None, False, {}

    @staticmethod
    def _run_in_subprocess(
        program: str,
        function_to_run: str,
        function_to_evolve: str,
        inputs: Any,
        result_queue: multiprocessing.Queue,
    ) -> None:
        try:
            namespace: dict = {'np': np, 'inf': float('inf')}
            exec(program, namespace)  # noqa: S102

            run_func = namespace[function_to_run]
            evolve_func = namespace[function_to_evolve]

            # Attempt Numba JIT on the evolved function (CPU only, works on Mac).
            # nopython=True gives maximum speedup; falls back silently if the
            # generated code uses constructs Numba doesn't support.
            try:
                import numba as _numba
                evolve_func = _numba.jit(nopython=True, cache=False)(evolve_func)
            except Exception:
                pass

            # Support two calling conventions:
            #   • simple:  inputs is a 1-D array → run_func(evolve_func, distances)
            #   • extended: inputs is a tuple/list of arrays → run_func(evolve_func, *inputs)
            #     Used to inject opaque data (e.g. target values) without putting
            #     it in the spec source where the LLM could read it.
            if isinstance(inputs, (tuple, list)):
                # Clip only numpy-array elements; pass others (e.g. target array)
                # without clipping so their values are not distorted.
                clipped = tuple(
                    np.clip(x, 0.2, 5.0) if (isinstance(x, np.ndarray) and i == 0)
                    else x
                    for i, x in enumerate(inputs)
                )
                raw = run_func(evolve_func, *clipped)
            else:
                distances = np.clip(inputs, 0.2, 5.0)
                raw = run_func(evolve_func, distances)

            # evaluate() may return a plain score OR a (score, metadata) tuple.
            # The metadata dict lets the spec pass extra information back to the
            # Evaluator — e.g. optimal parameter values to embed as defaults.
            metadata: dict = {}
            if isinstance(raw, (tuple, list)) and len(raw) == 2 and isinstance(raw[1], dict):
                score, metadata = raw[0], raw[1]
            else:
                score = raw

            if not isinstance(score, (int, float)):
                result_queue.put((None, False, {}))
                return

            result_queue.put((float(score), True, metadata))
        except Exception:
            result_queue.put((None, False, {}))


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """Analyses functions generated by LLMs and registers them in the database."""

    def __init__(
        self,
        database: programs_database.ProgramsDatabase,
        template: code_manipulation.Program,
        function_to_evolve: str,
        function_to_run: str,
        inputs: Sequence[Any],
        timeout_seconds: int = 30,
        on_register=None,
    ) -> None:
        """
        Args:
            on_register: Optional callback called after every successful
                registration as ``on_register(func_str: str, score: float)``.
                Use this to hook in a ProgressLogger.
        """
        self._database = database
        self._template = template
        self._function_to_evolve = function_to_evolve
        self._function_to_run = function_to_run
        self._inputs = inputs
        self._timeout_seconds = timeout_seconds
        self._sandbox = Sandbox()
        self._on_register = on_register

    def analyse(
        self,
        sample: str,
        island_id: int | None,
        version_generated: int | None,
    ) -> None:
        """Compiles `sample`, runs it on all inputs, and registers it if valid."""
        new_function, program = _sample_to_program(
            sample, version_generated, self._template, self._function_to_evolve)

        scores_per_test: dict = {}
        result_metadata: dict = {}
        for i, current_input in enumerate(self._inputs):
            output, ok, meta = self._sandbox.run(
                program=program,
                function_to_run=self._function_to_run,
                function_to_evolve=self._function_to_evolve,
                inputs=current_input,
                timeout_seconds=self._timeout_seconds,
            )
            if ok and output is not None and not _calls_ancestor(program, self._function_to_evolve):
                # Use the index as the key — works for both simple arrays and
                # tuple inputs (where numpy arrays are not hashable).
                scores_per_test[i] = output
                if meta:
                    result_metadata = meta  # keep metadata from last successful run

        if scores_per_test:
            # If evaluate() returned optimised parameter defaults, embed them
            # in the function signature so the LLM sees them in future prompts.
            if 'default_args' in result_metadata:
                new_function.args = result_metadata['default_args']

            self._database.register_program(new_function, island_id, scores_per_test)
            if self._on_register is not None:
                score = sum(scores_per_test.values()) / len(scores_per_test)
                # Pass the full function string (correct signature + body).
                self._on_register(str(new_function), score)
