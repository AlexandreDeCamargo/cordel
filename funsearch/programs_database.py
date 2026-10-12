"""Programs database implementing the evolutionary island algorithm."""
from collections.abc import Mapping, Sequence
import copy
import dataclasses
import logging
from typing import Any

import numpy as np
import scipy

from funsearch import code_manipulation
from funsearch import config as config_lib

Signature = tuple[float, ...]
ScoresPerTest = Mapping[Any, float]

DEFAULT_PROMPT_DOCSTRING = (
    'GGA exchange-correlation energy density at one grid point. '
    'rho >= 0 is electron density, sigma = |grad rho|^2 >= 0. '
    'Goal: minimize H2 dissociation-curve error vs FCI/6-31g. '
    'Use jnp ops only; coefficients must come from params[0..4]. '
    'Be physically motivated: think Slater, PBE, B88, LYP forms.'
)


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Returns the tempered softmax of 1D `logits`.

    Non-finite values (-inf, nan) are replaced with a very large negative
    number so they receive near-zero sampling probability instead of crashing.
    """
    if not np.issubdtype(logits.dtype, np.floating):
        logits = np.array(logits, dtype=np.float32)
    # -inf scores come from functions that produced no finite output at all.
    # Replace them with a large-negative finite value so softmax still runs.
    logits = np.where(np.isfinite(logits), logits, -1e38)
    result = scipy.special.softmax(logits / temperature, axis=-1)
    # Ensure probabilities sum exactly to 1.
    index = np.argmax(result)
    result[index] = 1 - np.sum(result[:index]) - np.sum(result[index + 1:])
    return result


def _reduce_score(scores_per_test: ScoresPerTest) -> float:
    """Reduces per-test scores to a single scalar."""
    return float(np.mean(list(scores_per_test.values())))


def _get_signature(scores_per_test: ScoresPerTest) -> Signature:
    """Represents test scores as a canonical tuple."""
    return tuple(scores_per_test[k] for k in sorted(scores_per_test.keys()))


@dataclasses.dataclass(frozen=True)
class Prompt:
    """A prompt produced by the database, to be sent to a Sampler.

    Attributes:
        code: Full program string ending with the header of the function to complete.
        version_generated: The version index of the function to be completed.
        island_id: Which island produced this prompt.
    """
    code: str
    version_generated: int
    island_id: int


class ProgramsDatabase:
    """A collection of programs organised as islands."""

    def __init__(
        self,
        config: config_lib.ProgramsDatabaseConfig,
        template: code_manipulation.Program,
        function_to_evolve: str,
        prompt_docstring: str = DEFAULT_PROMPT_DOCSTRING,
    ) -> None:
        self._config = config
        self._template = template
        self._function_to_evolve = function_to_evolve
        self._prompt_docstring = prompt_docstring

        self._islands: list[Island] = [
            Island(
                template,
                function_to_evolve,
                config.functions_per_prompt,
                config.cluster_sampling_temperature_init,
                config.cluster_sampling_temperature_period,
                prompt_docstring,
            )
            for _ in range(config.num_islands)
        ]
        self._best_score_per_island: list[float] = [-float('inf')] * config.num_islands
        self._best_program_per_island: list[code_manipulation.Function | None] = (
            [None] * config.num_islands)
        self._best_scores_per_test_per_island: list[ScoresPerTest | None] = (
            [None] * config.num_islands)
        self._prompts_since_reset: int = 0

    @property
    def best_score(self) -> float:
        """The highest score seen across all islands."""
        return max(self._best_score_per_island)

    def get_prompt(self) -> Prompt:
        """Returns a prompt from a randomly chosen island."""
        if self._prompts_since_reset >= self._config.reset_period:
            self._prompts_since_reset = 0
            self.reset_islands()
        self._prompts_since_reset += 1
        island_id = np.random.randint(len(self._islands))
        code, version_generated = self._islands[island_id].get_prompt()
        return Prompt(code, version_generated, island_id)

    def _register_program_in_island(
        self,
        program: code_manipulation.Function,
        island_id: int,
        scores_per_test: ScoresPerTest,
    ) -> None:
        self._islands[island_id].register_program(program, scores_per_test)
        score = _reduce_score(scores_per_test)
        if score > self._best_score_per_island[island_id]:
            self._best_program_per_island[island_id] = program
            self._best_scores_per_test_per_island[island_id] = scores_per_test
            self._best_score_per_island[island_id] = score
            logging.info('Island %d new best score: %s', island_id, score)

    def register_program(
        self,
        program: code_manipulation.Function,
        island_id: int | None,
        scores_per_test: ScoresPerTest,
    ) -> None:
        """Registers `program` in the database."""
        if island_id is None:
            for iid in range(len(self._islands)):
                self._register_program_in_island(program, iid, scores_per_test)
        else:
            self._register_program_in_island(program, island_id, scores_per_test)

    def reset_islands(self) -> None:
        """Resets the weaker half of islands, seeding them from the better half."""
        scores = np.array(self._best_score_per_island)
        indices_sorted = np.argsort(scores + np.random.randn(len(scores)) * 1e-6)
        n_reset = self._config.num_islands // 2
        reset_ids = indices_sorted[:n_reset]
        keep_ids = indices_sorted[n_reset:]
        founders = [i for i in keep_ids
                    if self._best_program_per_island[i] is not None]
        if not founders:
            return
        for island_id in reset_ids:
            self._islands[island_id] = Island(
                self._template,
                self._function_to_evolve,
                self._config.functions_per_prompt,
                self._config.cluster_sampling_temperature_init,
                self._config.cluster_sampling_temperature_period,
                self._prompt_docstring,
            )
            self._best_score_per_island[island_id] = -float('inf')
            founder_id = np.random.choice(founders)
            self._register_program_in_island(
                self._best_program_per_island[founder_id],
                island_id,
                self._best_scores_per_test_per_island[founder_id],
            )

    def print_top_functions(self, n: int = 3) -> None:
        """Prints the top-N scoring functions across all islands."""
        all_funcs = []
        for island in self._islands:
            for cluster in island._clusters.values():
                all_funcs.append((cluster.score, cluster.sample_program()))
        top = sorted(all_funcs, key=lambda x: x[0], reverse=True)[:n]
        print(f'\n{"=" * 60}')
        print(f'TOP {n} FUNCTIONS:')
        for i, (score, func) in enumerate(top, 1):
            print(f'\n#{i}  Score: {score:.6f}')
            print(str(func))
        print('=' * 60)


class Island:
    """A sub-population within the programs database."""

    def __init__(
        self,
        template: code_manipulation.Program,
        function_to_evolve: str,
        functions_per_prompt: int,
        cluster_sampling_temperature_init: float,
        cluster_sampling_temperature_period: int,
        prompt_docstring: str = DEFAULT_PROMPT_DOCSTRING,
    ) -> None:
        self._template = template
        self._function_to_evolve = function_to_evolve
        self._functions_per_prompt = functions_per_prompt
        self._cluster_sampling_temperature_init = cluster_sampling_temperature_init
        self._cluster_sampling_temperature_period = cluster_sampling_temperature_period
        self._prompt_docstring = prompt_docstring
        self._clusters: dict[Signature, Cluster] = {}
        self._num_programs: int = 0

    def register_program(
        self,
        program: code_manipulation.Function,
        scores_per_test: ScoresPerTest,
    ) -> None:
        """Stores a program in the appropriate cluster."""
        signature = _get_signature(scores_per_test)
        if signature not in self._clusters:
            self._clusters[signature] = Cluster(_reduce_score(scores_per_test), program)
        else:
            self._clusters[signature].register_program(program)
        self._num_programs += 1

    def get_prompt(self) -> tuple[str, int]:
        """Constructs a prompt from functions sampled in this island."""
        signatures = list(self._clusters.keys())
        cluster_scores = np.array([self._clusters[s].score for s in signatures])

        period = self._cluster_sampling_temperature_period
        temperature = self._cluster_sampling_temperature_init * (
            1 - (self._num_programs % period) / period)
        temperature = max(temperature, 1e-6)  # prevent division by zero at period boundary

        probabilities = _softmax(cluster_scores, temperature)
        functions_per_prompt = min(len(self._clusters), self._functions_per_prompt)
        idx = np.random.choice(len(signatures), size=functions_per_prompt, p=probabilities)

        chosen = [signatures[i] for i in idx]
        implementations = []
        scores = []
        for sig in chosen:
            cluster = self._clusters[sig]
            implementations.append(cluster.sample_program())
            scores.append(cluster.score)

        sorted_impls = [implementations[i] for i in np.argsort(scores)]
        version_generated = len(sorted_impls) + 1
        return self._generate_prompt(sorted_impls), version_generated

    def _generate_prompt(
        self,
        implementations: Sequence[code_manipulation.Function],
    ) -> str:
        """Creates a prompt with versioned implementations plus an empty header."""
        implementations = copy.deepcopy(implementations)

        versioned: list[code_manipulation.Function] = []
        for i, impl in enumerate(implementations):
            impl.name = f'{self._function_to_evolve}_v{i}'
            if impl.feedback:
                impl.docstring = impl.feedback
            elif i >= 1:
                impl.docstring = (
                    f'Improved version of `{self._function_to_evolve}_v{i - 1}`. '
                    + self._prompt_docstring
                )
            # Handle recursive self-calls.
            impl_str = code_manipulation.rename_function_calls(
                str(impl), self._function_to_evolve, impl.name)
            versioned.append(code_manipulation.text_to_function(impl_str))

        # Add an empty header for the next version (what the LLM will complete).
        next_v = len(implementations)
        header = dataclasses.replace(
            implementations[-1],
            name=f'{self._function_to_evolve}_v{next_v}',
            body='',
            docstring=(
                f'Improved version of `{self._function_to_evolve}_v{next_v - 1}`. '
                + self._prompt_docstring
            ),
        )
        versioned.append(header)

        prompt = dataclasses.replace(self._template, functions=versioned)
        return str(prompt)


class Cluster:
    """A group of programs with the same performance signature."""

    def __init__(self, score: float, implementation: code_manipulation.Function):
        self._score = score
        self._programs: list[code_manipulation.Function] = [implementation]
        self._lengths: list[int] = [len(str(implementation))]

    @property
    def score(self) -> float:
        return self._score

    def register_program(self, program: code_manipulation.Function) -> None:
        self._programs.append(program)
        self._lengths.append(len(str(program)))

    def sample_program(self) -> code_manipulation.Function:
        """Samples a program, favouring shorter implementations."""
        lengths = np.array(self._lengths)
        normalized = (lengths - lengths.min()) / (lengths.max() + 1e-6)
        probabilities = _softmax(-normalized, temperature=1.0)
        return np.random.choice(self._programs, p=probabilities)
