import numpy as np
import random
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.optimize import minimize
from collections import defaultdict
from typing import List, Tuple, Dict

from tqdm import tqdm 

class LLMGenerator:
    """Wrapper for LLM generation with improved sampling."""
    
    def __init__(self, model_name: str = "gpt2", max_length: int = 256):
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_length = max_length
    
    def generate_candidates(self, prompt: str, num_samples: int = 10) -> List[str]:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length  # Add max_length parameter
        )
        outputs = self.model.generate(
            inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=50,
            num_return_sequences=num_samples,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.8,
            pad_token_id=self.tokenizer.eos_token_id,
            max_length=self.max_length  # Add max_length here too
        )
        return [self.tokenizer.decode(output, skip_special_tokens=True) for output in outputs]

class ExpressionEvaluator:
    """Enhanced evaluator for potential functions."""
    
    def __init__(self, target_r: np.ndarray, target_potential: np.ndarray):
        self.target_r = target_r
        self.target_potential = target_potential
        self.bounds = [(0.1, 10.0), (0.1, 10.0)]  # Bounds for epsilon and sigma
        self.cache = {}  # Cache for already evaluated expressions
    
    def evaluate(self, expression: str) -> Tuple[float, float, float]:
        if expression in self.cache:
            return self.cache[expression]
            
        try:
            local_vars = {"r": self.target_r, "epsilon": None, "sigma": None, "np": np}
            exec(expression, {}, local_vars)
            func = local_vars["lennard_jones_potential"]
            
            def mse(params):
                epsilon, sigma = params
                predicted = func(self.target_r, epsilon, sigma)
                return np.mean((predicted - self.target_potential) ** 2)
            
            result = minimize(mse, [1.0, 1.0], bounds=self.bounds)
            if result.success:
                score = result.fun
                eps, sig = result.x
                self.cache[expression] = (score, float(eps), float(sig))
                return self.cache[expression]
        except:
            pass
        
        # Return default values if evaluation fails
        default_score = float('inf')
        default_eps = random.uniform(0.1, 10.0)
        default_sig = random.uniform(0.1, 10.0)
        self.cache[expression] = (default_score, default_eps, default_sig)
        return self.cache[expression]

class Island:
    """Island implementation with improved evolutionary operators."""
    
    def __init__(self, initial_population: List[Tuple[str, float, float]]):
        self.population = initial_population
        self.age = 0
    
    def evolve(self, evaluator: ExpressionEvaluator, mutation_rate: float = 0.3) -> None:
        # Evaluate all individuals
        evaluated = []
        for expr, eps, sig in self.population:
            score, opt_eps, opt_sig = evaluator.evaluate(expr)
            evaluated.append((score, expr, opt_eps, opt_sig))
        
        # Sort by fitness
        evaluated.sort(key=lambda x: x[0])
        self.population = [(expr, eps, sig) for (score, expr, eps, sig) in evaluated]
        self.age += 1
        
        # Apply evolutionary operators
        new_pop = []
        pop_size = len(self.population)
        
        # Elitism - keep top 20%
        new_pop.extend(self.population[:pop_size//5])
        
        # Tournament selection and crossover
        while len(new_pop) < pop_size:
            parent1 = self._tournament_select(evaluated)
            parent2 = self._tournament_select(evaluated)
            child = self._crossover(parent1, parent2)
            new_pop.append(child)
        
        # Mutation
        for i in range(1, len(new_pop)):  # Skip elites
            if random.random() < mutation_rate:
                new_pop[i] = self._mutate(new_pop[i])
        
        self.population = new_pop
    
    def _tournament_select(self, evaluated: List[Tuple]) -> Tuple[str, float, float]:
        candidates = random.sample(evaluated, min(5, len(evaluated)))
        return min(candidates, key=lambda x: x[0])[1:]
    
    def _crossover(self, parent1: Tuple, parent2: Tuple) -> Tuple[str, float, float]:
        expr1, eps1, sig1 = parent1
        expr2, eps2, sig2 = parent2
        
        # Handle None values for epsilon and sigma
        eps1 = eps1 if eps1 is not None else random.uniform(0.1, 10.0)
        eps2 = eps2 if eps2 is not None else random.uniform(0.1, 10.0)
        sig1 = sig1 if sig1 is not None else random.uniform(0.1, 10.0)
        sig2 = sig2 if sig2 is not None else random.uniform(0.1, 10.0)
        
        # Semantic crossover - combine parts of mathematical expressions
        tokens1 = re.findall(r"[\w.]+|[-+*/()^]", expr1)
        tokens2 = re.findall(r"[\w.]+|[-+*/()^]", expr2)
        
        if len(tokens1) > 3 and len(tokens2) > 3:
            cross_point = random.randint(1, min(len(tokens1), len(tokens2))-1)
            new_expr = ' '.join(tokens1[:cross_point] + tokens2[cross_point:])
            new_eps = (eps1 + eps2) / 2
            new_sig = (sig1 + sig2) / 2
            return (new_expr, new_eps, new_sig)
        return parent1 
    
    def _mutate(self, individual: Tuple) -> Tuple[str, float, float]:
        expr, eps, sig = individual
        mutations = [
            self._mutate_coefficients,
            self._mutate_operations,
            self._mutate_parameters
        ]
        return random.choice(mutations)(expr, eps, sig)
    
    def _mutate_coefficients(self, expr: str, eps: float, sig: float) -> Tuple[str, float, float]:
        # Find and modify numerical coefficients
        def modify_match(match):
            num = float(match.group())
            return str(num * random.uniform(0.8, 1.2))
        
        new_expr = re.sub(r"\d+\.?\d*", modify_match, expr)
        return new_expr, eps * random.uniform(0.9, 1.1), sig * random.uniform(0.9, 1.1)
    
    def _mutate_operations(self, expr: str, eps: float, sig: float) -> Tuple[str, float, float]:
        # Change mathematical operations
        ops = [('+', '-'), ('*', '/'), ('**', '*')]
        for op1, op2 in ops:
            if op1 in expr:
                return expr.replace(op1, op2), eps, sig
        return (expr, eps, sig)
    
    def _mutate_parameters(self, expr: str, eps: float, sig: float) -> Tuple[str, float, float]:
        # Adjust epsilon and sigma more significantly for older islands
        factor = 1 + (0.1 * self.age)  # Increase mutation range with island age
        new_eps = eps * random.uniform(1/factor, factor)
        new_sig = sig * random.uniform(1/factor, factor)
        return (expr, new_eps, new_sig)

class FunSearchOptimizer:
    """Main optimization class implementing the FunSearch architecture."""
    
    def __init__(self, prompt: str, target_r: np.ndarray, target_potential: np.ndarray):
        self.llm = LLMGenerator()
        self.evaluator = ExpressionEvaluator(target_r, target_potential)
        self.prompt = prompt
        self.database = []  # Stores (expression, epsilon, sigma, score)
        self.islands = []
    
    def initialize_islands(self, num_islands: int = 4, population_size: int = 25) -> None:
        # Generate initial population using LLM and predefined expressions
        predefined = [
            "return 4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)",
            "return epsilon * (sigma / r)",
            "return epsilon * (sigma / r) ** 2",
            "return epsilon * np.sin(sigma * r)",
            "return epsilon * np.exp(-sigma * r)",
            "return epsilon * (sigma / r) ** 6",
            "return epsilon * (sigma / r) ** 12",
            "return epsilon * (1 / (1 + np.exp(-sigma * r)))"
        ]
        
        llm_generated = self.llm.generate_candidates(self.prompt, num_samples=population_size*2)
        all_candidates = predefined + [extract_function(code) for code in llm_generated]
        all_candidates = [c for c in all_candidates if c is not None]
        
        # Distribute candidates to islands
        candidates_per_island = len(all_candidates) // num_islands
        for i in range(num_islands):
            start = i * candidates_per_island
            end = start + candidates_per_island
            island_pop = [
                (expr, random.uniform(0.1, 10.0), random.uniform(0.1, 10.0))
                for expr in all_candidates[start:end]
            ]
            self.islands.append(Island(island_pop))
    
    def run_evolution(self, generations: int = 20, migration_interval: int = 5) -> None:
        with tqdm(total=generations, desc="Evolution Progress") as pbar:
            for gen in range(generations):
                # Evolve each island
                for island in self.islands:
                    island.evolve(self.evaluator)
                    
                    # Update database with island's best
                    best_expr, best_eps, best_sig = island.population[0]
                    score, _, _ = self.evaluator.evaluate(best_expr)
                    self.database.append((best_expr, best_eps, best_sig, score))
                
                # Migration between islands
                if gen % migration_interval == 0 and gen > 0:
                    self._migrate_between_islands()
                
                # Update progress bar
                pbar.update(1)
                pbar.set_postfix({
                    'Best MSE': f"{min(x[3] for x in self.database):.4f}" if self.database else "N/A"
                })
                
                # Print current best every 5 generations
                if gen % 5 == 0:
                    self._print_progress()
    
    def _migrate_between_islands(self, migrants_per_island: int = 2) -> None:
        # Select best migrants from each island
        migrants = []
        for island in self.islands:
            migrants.extend(island.population[:migrants_per_island])
        
        # Distribute migrants to other islands
        for i, island in enumerate(self.islands):
            # Receive migrants from other islands
            receiving = [m for j, m in enumerate(migrants) if j % len(self.islands) != i]
            island.population[-len(receiving):] = receiving  # Replace worst individuals
    
    def _print_progress(self) -> None:
        if not self.database:
            return
            
        # Get best from database
        self.database.sort(key=lambda x: x[3])
        best_expr, best_eps, best_sig, best_score = self.database[0]
        
        print(f"\nCurrent best (MSE: {best_score:.6f}):")
        print(f"Expression: {best_expr}")
        print(f"Epsilon: {best_eps:.4f}, Sigma: {best_sig:.4f}")
    
    def get_best_solution(self) -> Tuple[str, float, float]:
        self.database.sort(key=lambda x: x[3])
        return self.database[0][:3]

def extract_function(code: str) -> str:
    """Extract the function definition from generated code."""
    match = re.search(
        r"def lennard_jones_potential\(r, epsilon, sigma\):.*?(return.*?)(?=\n\S|\Z)",
        code,
        re.DOTALL,
    )
    return match.group(0).strip() if match else None

# Example usage
if __name__ == "__main__":
    # Define target potential (Lennard-Jones with epsilon=1.0, sigma=1.0)
    target_r = np.linspace(0.9, 2.5, 100)
    target_potential = 4 * 1.0 * ((1.0 / target_r) ** 12 - (1.0 / target_r) ** 6)
    
    # Define prompt
    prompt = """
def interatomic_potential(r):
"""
    
    # Run optimization
    optimizer = FunSearchOptimizer(prompt, target_r, target_potential)
    optimizer.initialize_islands(num_islands=4, population_size=10)
    optimizer.run_evolution(generations=20)
    
    # Get best solution
    best_expr, best_eps, best_sig = optimizer.get_best_solution()
    print("\nFinal best solution:")
    print(best_expr)
    print(f"Optimized parameters - epsilon: {best_eps:.4f}, sigma: {best_sig:.4f}")