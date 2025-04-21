"""Complete FunSearch pipeline for LJ potential discovery with Hugging Face integration."""
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import code_manipulation, evaluator, programs_database, sampler
import config as config_lib
# import Any 

from evaluator import PhysicsEvaluator  # Import your existing evaluator

# 1. Physics-Specific Evaluator
class PhysicsEvaluator(evaluator.PhysicsEvaluator):
    def __init__(self, database, template, reference_data,timeout_seconds):
        super().__init__(
            database=database,
            template=template,
            function_to_evolve='lj_potential',
            function_to_run='evaluate_potential',
            reference_data = reference_data
        )
        self.reference_data = reference_data

    def _evaluate_implementation(self, program: str, function_to_run: str, input):
        """Core physics evaluation logic"""
        r = input['r_values']
        try:
            # Execute in isolated namespace
            local_vars = {'np': np}
            exec(program, {}, local_vars)
            potential_func = local_vars['lj_potential']
            
            # Calculate energy error
            energy = np.array([potential_func(ri) for ri in r])
            energy_error = np.mean((energy - input['energy'])**2)
            
            # Calculate virial error (finite difference)
            h = 1e-5
            virial = -r * np.array([(potential_func(ri+h)-potential_func(ri-h))/(2*h) for ri in r])
            virial_error = np.mean((virial - input['virial'])**2)
            
            return {
                'energy_error': energy_error,
                'virial_error': virial_error,
                'score': 0.7*energy_error + 0.3*virial_error
            }
        except Exception as e:
            return {'error': str(e)}

# 2. Physics-Optimized LLM
class PhysicsLLM(sampler.LLM):
    def __init__(self, samples_per_prompt: int, model_name: str = "codellama/CodeLlama-7b-hf"):
        super().__init__(samples_per_prompt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
    def _draw_sample(self, prompt: str) -> str:
        """Generates physics-constrained potentials"""
        inputs = self.tokenizer(
            prompt + "\n# Generate improved LJ potential (must use r and inverse powers only):\n"
            "def lj_potential(r):\n",
            return_tensors="pt"
        ).to(self.device)
        
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            do_sample=True
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

def get_config() -> config_lib.Config:
    """Returns properly configured Config object"""
    return config_lib.Config(
        programs_database=config_lib.ProgramsDatabaseConfig(
            functions_per_prompt=4,
            num_islands=5,
            reset_period=3600,
            cluster_sampling_temperature_init=0.1,
            cluster_sampling_temperature_period=30000
        ),
        num_samplers=2,
        num_evaluators=2,
        samples_per_prompt=4
    )

# 3. Main Execution
def run_lj_discovery():
    config = get_config()
    
    # Reference data
    r = np.linspace(0.9, 2.5, 100)
    reference_data = {
        'r_values': r,
        'energy': 4*(r**-12 - r**-6),
        'virial': -r * 4*(-12*r**-13 + 6*r**-7)
    }

    # Program template
    specification = """
@funsearch.evolve
def lj_potential(r: float) -> float:
    \"\"\"The potential function to optimize.\"\"\"
    return 4.0 * (r**-12 - r**-6)

@funsearch.run
def evaluate_potential(ref_data: dict) -> dict:
    \"\"\"Evaluates potential against reference data.\"\"\"
    return {'energy_error': 0.0, 'virial_error': 0.0}
    """
    
    # Initialize components
    template = code_manipulation.text_to_program(specification)
    database = programs_database.ProgramsDatabase(
        config.programs_database, template, 'lj_potential')
    
    # Pass timeout to PhysicsEvaluator directly
    evaluators = [
        PhysicsEvaluator(
            database,
            template,
            reference_data,
            timeout_seconds=30  # Pass timeout here instead of Config
        )
        for _ in range(config.num_evaluators)
    ]
    
    # Register initial implementation
    evaluators[0].analyse(
        template.get_function('lj_potential').body,
        island_id=None,
        version_generated=None
    )

    # Create and run samplers
    samplers = [
        sampler.Sampler(
            database,
            evaluators,
            config.samples_per_prompt,
            llm=PhysicsLLM(config.samples_per_prompt)
        )
        for _ in range(config.num_samplers)
    ]
    
    print("Starting LJ potential optimization...")
    for s in samplers:
        s.sample()

if __name__ == "__main__":
    run_lj_discovery()