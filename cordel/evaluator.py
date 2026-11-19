"""Evaluator: compiles LLM-generated code and scores it."""
import ast
import copy
import multiprocessing
import sys
import textwrap
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from cordel import code_manipulation
from cordel import programs_database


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
        print('  [trim] empty input', file=sys.stderr)
        return ''

    # Strip markdown code fences (```python ... ```) that some LLMs add.
    lines = generated_code.splitlines()
    stripped_lines = []
    for line in lines:
        s = line.strip()
        if s in ('```python', '```py', '```', '```\n'):
            continue
        stripped_lines.append(line)
    generated_code = '\n'.join(stripped_lines)

    if not generated_code.strip():
        print('  [trim] empty after stripping markdown fences', file=sys.stderr)
        return ''

    # Ensure every non-empty line is indented (4 spaces minimum).
    # The LLM may return fully unindented code, partially indented code,
    # or a mix — we fix all cases by adding indent to any line that lacks it.
    lines = generated_code.splitlines()
    fixed_lines = []
    for line in lines:
        if line.strip() and not (line.startswith('    ') or line.startswith('\t')):
            fixed_lines.append('    ' + line)
        else:
            fixed_lines.append(line)
    generated_code = '\n'.join(fixed_lines)

    code = f'def fake_function_header():\n{generated_code}'
    tree = None
    trimmed_lines = 0
    while tree is None:
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            # Trim from the offending line backwards until the code parses.
            lines = code.splitlines()
            if e.lineno is None or e.lineno <= 1:
                preview = generated_code.strip().split('\n')[0][:60]
                print(f'  [trim] SyntaxError destroyed entire body: {e}  |  {preview}',
                      file=sys.stderr)
                return ''
            trimmed_lines += 1
            code = '\n'.join(lines[:e.lineno - 1])
    if trimmed_lines > 0:
        print(f'  [trim] trimmed {trimmed_lines} lines due to SyntaxError',
              file=sys.stderr)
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
            print(f'  [sandbox] SKIP: empty program or missing {function_to_run}',
                  file=sys.stderr)
            return None, False, {'error': 'empty program or missing function'}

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
            return None, False, {'error': f'TIMEOUT after {timeout_seconds}s'}

        if not result_queue.empty():
            return result_queue.get_nowait()
        return None, False, {'error': 'subprocess crashed (no output)'}

    @staticmethod
    def _run_in_subprocess(
        program: str,
        function_to_run: str,
        function_to_evolve: str,
        inputs: Any,
        result_queue: multiprocessing.Queue,
    ) -> None:
        try:
            namespace: dict = {'np': np, 'inf': float('inf'),
                               '__program__': program}
            exec(program, namespace)  # noqa: S102

            run_func = namespace[function_to_run]
            evolve_func = namespace[function_to_evolve]

            if isinstance(inputs, (tuple, list)):
                raw = run_func(evolve_func, *inputs)
            else:
                raw = run_func(evolve_func, inputs)

            # evaluate() may return a plain score OR a (score, metadata) tuple.
            metadata: dict = {}
            if isinstance(raw, (tuple, list)) and len(raw) == 2 and isinstance(raw[1], dict):
                score, metadata = raw[0], raw[1]
            else:
                score = raw

            if not isinstance(score, (int, float)):
                result_queue.put((None, False, {
                    'error': f'score is {type(score).__name__}, not a number'}))
                return

            result_queue.put((float(score), True, metadata))
        except Exception as e:
            err_msg = f'{type(e).__name__}: {e}'
            result_queue.put((None, False, {'error': err_msg}))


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
                registration as ``on_register(func_str, score, metadata,
                island_id)``.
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
        self._seen_bodies = set()

    def analyse(
        self,
        sample: str,
        island_id: int | None,
        version_generated: int | None,
    ) -> None:
        """Compiles `sample`, runs it on all inputs, and registers it if valid."""
        new_function, program = _sample_to_program(
            sample, version_generated, self._template, self._function_to_evolve)

        # Skip empty bodies — the LLM sometimes returns nothing useful.
        if not new_function.body.strip():
            preview = sample.strip()[:60] if sample.strip() else '(empty)'
            print(f'  [eval] EMPTY BODY after parsing: {preview}')
            return

        try:
            key = ast.unparse(ast.parse(textwrap.dedent(new_function.body)))
        except SyntaxError:
            key = new_function.body.strip()
        if key in self._seen_bodies:
            print(f'  [eval] SKIP: duplicate of an already evaluated body')
            return
        self._seen_bodies.add(key)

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
                scores_per_test[i] = output
                if meta:
                    result_metadata = meta
            else:
                body_preview = new_function.body.strip().split('\n')[0][:60]
                if not ok:
                    err = meta.get('error', 'unknown') if meta else 'unknown'
                    print(f'  [eval] FAILED: {err}  |  {body_preview}')
                elif output is None:
                    print(f'  [eval] FAILED: score is None  |  {body_preview}')
                elif _calls_ancestor(program, self._function_to_evolve):
                    print(f'  [eval] FAILED: calls ancestor  |  {body_preview}')

        if scores_per_test:
            # Embed optimised params in the function signature so the LLM
            # sees them in future prompts.
            if 'default_args' in result_metadata:
                new_function.args = result_metadata['default_args']
            if 'feedback' in result_metadata:
                new_function.feedback = result_metadata['feedback']

            self._database.register_program(new_function, island_id, scores_per_test)
            if self._on_register is not None:
                score = sum(scores_per_test.values()) / len(scores_per_test)
                # Pass the full function string (correct signature + body).
                self._on_register(str(new_function), score, result_metadata, island_id)
        else:
            body_preview = new_function.body.strip().split('\n')[0][:60]
            print(f'  [eval] DISCARDED (0/{len(self._inputs)} tests passed): {body_preview}')
