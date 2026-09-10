"""Configuration of a FunSearch experiment."""
import dataclasses


@dataclasses.dataclass(frozen=True)
class ProgramsDatabaseConfig:
    """Configuration of a ProgramsDatabase.

    Attributes:
        functions_per_prompt: Number of previous programs to include in prompts.
        num_islands: Number of islands for diversity.
        reset_period: How often (in prompts) to reset weaker islands.
        cluster_sampling_temperature_init: Initial softmax temperature.
        cluster_sampling_temperature_period: Period of temperature decay.
    """
    functions_per_prompt: int = 2
    num_islands: int = 4
    reset_period: int = 20
    cluster_sampling_temperature_init: float = 0.1
    cluster_sampling_temperature_period: int = 300


@dataclasses.dataclass(frozen=True)
class Config:
    """Configuration of a FunSearch experiment.

    Attributes:
        programs_database: Configuration of the evolutionary algorithm.
        num_samplers: Number of Samplers (parallelism).
        num_evaluators: Number of Evaluators (parallelism).
        samples_per_prompt: LLM samples per prompt.
    """
    programs_database: ProgramsDatabaseConfig = dataclasses.field(
        default_factory=ProgramsDatabaseConfig)
    num_samplers: int = 1
    num_evaluators: int = 1 
    samples_per_prompt: int = 4
