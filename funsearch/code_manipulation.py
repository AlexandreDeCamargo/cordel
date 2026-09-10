"""Tools for manipulating Python code.

Two main data classes:
- Function: name, args, body, optional return type and docstring.
- Program: a preface (imports, globals, classes) followed by a list of Functions.
"""
import ast
from collections.abc import Iterator, MutableSet, Sequence
import dataclasses
import io
import logging
import tokenize


@dataclasses.dataclass
class Function:
    """A parsed Python function."""

    name: str
    args: str
    body: str
    return_type: str | None = None
    docstring: str | None = None
    feedback: str | None = None

    def __str__(self) -> str:
        return_type = f' -> {self.return_type}' if self.return_type else ''
        function = f'def {self.name}({self.args}){return_type}:\n'
        if self.docstring:
            # Use 4-space indentation, consistent with PEP 8.
            new_line = '\n' if self.body else ''
            function += f'    """{self.docstring}"""{new_line}'
        function += self.body + '\n\n'
        return function

    def __setattr__(self, name: str, value: str) -> None:
        # Strip leading/trailing newlines from body.
        if name == 'body':
            value = value.strip('\n')
        # Strip triple-quote markers from docstring.
        if name == 'docstring' and value is not None:
            if '"""' in value:
                value = value.strip()
                value = value.replace('"""', '')
        super().__setattr__(name, value)


@dataclasses.dataclass(frozen=True)
class Program:
    """A parsed Python program."""

    # Everything from the start of the file up to the first function.
    preface: str
    functions: list[Function]

    def __str__(self) -> str:
        program = f'{self.preface}\n' if self.preface else ''
        program += '\n'.join([str(f) for f in self.functions])
        return program

    def find_function_index(self, function_name: str) -> int:
        """Returns the index of the named function."""
        names = [f.name for f in self.functions]
        count = names.count(function_name)
        if count == 0:
            raise ValueError(
                f'Function {function_name!r} not found in program:\n{self}')
        if count > 1:
            raise ValueError(
                f'Function {function_name!r} appears more than once in program:\n{self}')
        return names.index(function_name)

    def get_function(self, function_name: str) -> Function:
        return self.functions[self.find_function_index(function_name)]


class ProgramVisitor(ast.NodeVisitor):
    """Parses source code into a Program object.

    Note: function decorators are not stored (stripped from output).
    """

    def __init__(self, sourcecode: str):
        self._codelines: list[str] = sourcecode.splitlines()
        self._preface: str = ''
        self._functions: list[Function] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Collects information about each top-level function."""
        if node.col_offset != 0:
            self.generic_visit(node)
            return

        # Preface is everything before the first function (or its decorators).
        if not self._functions:
            if node.decorator_list:
                start = min(d.lineno for d in node.decorator_list)
                self._preface = '\n'.join(self._codelines[:start - 1])
            else:
                self._preface = '\n'.join(self._codelines[:node.lineno - 1])

        function_end_line = node.end_lineno
        body_start_line = node.body[0].lineno - 1

        # Extract docstring separately so it is not duplicated in the body.
        docstring = None
        if isinstance(node.body[0], ast.Expr):
            try:
                val = ast.literal_eval(ast.unparse(node.body[0].value))
                if isinstance(val, str):
                    docstring = val
                    body_start_line = (
                        node.body[1].lineno - 1
                        if len(node.body) > 1
                        else function_end_line
                    )
            except (ValueError, SyntaxError):
                pass

        self._functions.append(Function(
            name=node.name,
            args=ast.unparse(node.args),
            return_type=ast.unparse(node.returns) if node.returns else None,
            docstring=docstring,
            body='\n'.join(self._codelines[body_start_line:function_end_line]),
        ))
        self.generic_visit(node)

    def return_program(self) -> Program:
        return Program(preface=self._preface, functions=self._functions)


def text_to_program(text: str) -> Program:
    """Parses Python source text into a Program object."""
    try:
        tree = ast.parse(text)
        visitor = ProgramVisitor(text)
        visitor.visit(tree)
        return visitor.return_program()
    except Exception as e:
        logging.warning('Failed to parse program: %s', text)
        raise


def text_to_function(text: str) -> Function:
    """Parses Python source text containing exactly one function."""
    program = text_to_program(text)
    if len(program.functions) != 1:
        raise ValueError(
            f'Expected 1 function, got {len(program.functions)}: {program.functions}')
    return program.functions[0]


def _tokenize(code: str) -> Iterator[tokenize.TokenInfo]:
    code_bytes = code.encode()
    return tokenize.tokenize(io.BytesIO(code_bytes).readline)


def _untokenize(tokens: Sequence[tokenize.TokenInfo]) -> str:
    return tokenize.untokenize(tokens).decode()


def _yield_token_and_is_call(
        code: str) -> Iterator[tuple[tokenize.TokenInfo, bool]]:
    """Yields each token with a bool indicating if it is a function call."""
    try:
        tokens = _tokenize(code)
        prev_token = None
        is_attribute_access = False
        for token in tokens:
            if (prev_token and
                    prev_token.type == tokenize.NAME and
                    token.type == tokenize.OP and
                    token.string == '('):
                yield prev_token, not is_attribute_access
                is_attribute_access = False
            else:
                if prev_token:
                    is_attribute_access = (
                        prev_token.type == tokenize.OP and
                        prev_token.string == '.'
                    )
                    yield prev_token, False
            prev_token = token
        if prev_token:
            yield prev_token, False
    except Exception as e:
        logging.warning('Failed to tokenize: %s', code)
        raise


def rename_function_calls(code: str, source_name: str, target_name: str) -> str:
    """Renames all calls to `source_name` to `target_name` in `code`."""
    if source_name not in code:
        return code
    modified_tokens = []
    for token, is_call in _yield_token_and_is_call(code):
        if is_call and token.string == source_name:
            modified_tokens.append(tokenize.TokenInfo(
                type=token.type,
                string=target_name,
                start=token.start,
                end=token.end,
                line=token.line,
            ))
        else:
            modified_tokens.append(token)
    return _untokenize(modified_tokens)


def get_functions_called(code: str) -> MutableSet[str]:
    """Returns the set of all function names called in `code`."""
    return {token.string for token, is_call in _yield_token_and_is_call(code)
            if is_call}


def yield_decorated(code: str, module: str, name: str) -> Iterator[str]:
    """Yields names of functions decorated with `@module.name` in `code`."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for decorator in node.decorator_list:
                attribute = None
                if isinstance(decorator, ast.Attribute):
                    attribute = decorator
                elif isinstance(decorator, ast.Call):
                    attribute = decorator.func
                if (attribute is not None
                        and isinstance(attribute.value, ast.Name)
                        and attribute.value.id == module
                        and attribute.attr == name):
                    yield node.name
