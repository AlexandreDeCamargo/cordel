"""Physics-optimized sampler for Lennard-Jones potential discovery."""
from collections.abc import Collection, Sequence
import numpy as np
import textwrap

import evaluator
import programs_database

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

class LLM:
    """Language model with physics-aware modifications for potential generation."""
    
    def __init__(self, samples_per_prompt: int) -> None:
        self._samples_per_prompt = samples_per_prompt
        self._physics_constraints = textwrap.dedent("""
        # Required physical properties:
        # 1. Must be function of interatomic distance 'r'
        # 2. Must include repulsive (positive) term at short distances
        # 3. Must include attractive (negative) term at medium distances
        # 4. Must approach zero as r → ∞
        # 5. No singularities for r > 0.8σ
        
        # Recommended mathematical form:
        # V(r) = Σ(a_n/r^n) - Σ(b_m/r^m) where n > m > 0
        
        # Avoid:
        # - logarithms, square roots, or fractional exponents
        # - discontinuous functions
        # - non-physical divergences
        """)

    def _draw_sample(self, prompt: str) -> str:
        """Generates a physics-constrained potential function."""
        # Add physics constraints to prompt
        constrained_prompt = f"{prompt}\n{self._physics_constraints}"
        
        # Call actual LLM implementation (implementation specific)
        raw_sample = self._call_llm_api(constrained_prompt)
        
        # Post-process to ensure basic validity
        return self._postprocess_sample(raw_sample)

    def _call_llm_api(self, prompt: str) -> str:
        """Implementation-specific LLM call."""
        # Replace with actual LLM API call
        return "    return 1.0/r**12 - 2.0/r**6  # Default LJ potential"

    def _postprocess_sample(self, raw_sample: str) -> str:
        """Ensures generated code meets minimum requirements."""
        lines = []
        for line in raw_sample.split('\n'):
            # Skip import statements and empty lines
            stripped = line.strip()
            if stripped.startswith('import ') or not stripped:
                continue
            # Maintain proper indentation
            if not line.startswith(('    ', 'def ')) and stripped:
                line = '    ' + line
            lines.append(line)
        
        # Add default return if missing
        if not any('return ' in line for line in lines):
            lines.append('    return 0.0  # Default potential')
            
        return '\n'.join(lines)

    def draw_samples(self, prompt: str) -> Collection[str]:
        """Returns multiple physics-constrained potential functions."""
        return [self._draw_sample(prompt) for _ in range(self._samples_per_prompt)]

class HuggingFaceLLM(LLM):
    """Hugging Face LLM wrapper for physics-aware potential generation."""
    
    def __init__(self, samples_per_prompt: int, model_name: str = "codellama/CodeLlama-7b-hf"):
        super().__init__(samples_per_prompt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        self.model.eval()
        
    def _draw_sample(self, prompt: str) -> str:
        """Generates code using Hugging Face model with physics constraints."""
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


class Sampler:
    """Sampler implementation for LJ potential discovery (unchanged structure)."""
    
    def __init__(
        self,
        database: programs_database.ProgramsDatabase,
        evaluators: Sequence[evaluator.PhysicsEvaluator],
        samples_per_prompt: int,
        llm: any 
    ) -> None:
        self._database = database
        self._evaluators = evaluators
        self._llm = LLM(samples_per_prompt)

    def sample(self) -> None:
        """Continuously samples and evaluates potential functions."""
        while True:
            prompt = self._database.get_prompt()
            samples = self._llm.draw_samples(prompt.code)
            
            # This loop can be parallelized
            for sample in samples:
                chosen_evaluator = np.random.choice(self._evaluators)
                chosen_evaluator.analyse(
                    sample,
                    prompt.island_id,
                    prompt.version_generated
                )

class PhysicsSampler(Sampler):
    """Sampler using Hugging Face LLM for physics potential generation."""
    
    def __init__(
        self,
        database: programs_database.ProgramsDatabase,
        evaluators: Sequence[evaluator.PhysicsEvaluator],
        samples_per_prompt: int,
        model_name: str = "codellama/CodeLlama-7b-hf"
    ):
        super().__init__(database, evaluators, samples_per_prompt)
        # Replace the default LLM with our Hugging Face version
        self._llm = HuggingFaceLLM(samples_per_prompt, model_name)