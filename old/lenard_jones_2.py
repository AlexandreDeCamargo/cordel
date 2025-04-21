import numpy as np
import random
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load the LLM and tokenizer
checkpoint = "Salesforce/codegen-350M-mono"
model = AutoModelForCausalLM.from_pretrained(checkpoint)
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
tokenizer.pad_token = tokenizer.eos_token
# Define the prompt
prompt = """
def lennard_jones_potential(r, epsilon, sigma):
    \"\"\"Lennard-Jones potential\"\"\"
"""

# Generate candidate expressions using the LLM
def generate_candidate_expressions(prompt, num_candidates=10):
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
    outputs = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=50,
        num_return_sequences=num_candidates,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )
    candidates = [tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
    return candidates

# Evaluate candidate expressions
def evaluate_expression(expression, target_r, target_potential):
    try:
        local_vars = {"r": target_r, "epsilon": 1.0, "sigma": 1.0}
        exec(expression, {}, local_vars)
        predicted_potential = local_vars["lennard_jones_potential"](target_r, 1.0, 1.0)
        return np.sum((predicted_potential - target_potential) ** 2),
    except:
        return float("inf"),  # Return infinity for invalid expressions

# Evolutionary algorithm
def funsearch(prompt, target_r, target_potential, num_generations=10, population_size=20):
    # Generate initial population
    population = generate_candidate_expressions(prompt, num_candidates=population_size)
    
    for generation in range(num_generations):
        # Evaluate population
        fitnesses = [evaluate_expression(expr, target_r, target_potential) for expr in population]
        
        # Select the best candidates
        sorted_population = [x for _, x in sorted(zip(fitnesses, population))]
        population = sorted_population[:population_size // 2]
        
        # Generate new candidates using mutation and crossover
        new_population = []
        for _ in range(population_size // 2):
            parent1, parent2 = random.choices(population, k=2)
            child = parent1[:len(parent1)//2] + parent2[len(parent2)//2:]  # Simple crossover
            new_population.append(child)
        
        population += new_population
    
    # Return the best expression
    best_expression = min(population, key=lambda x: evaluate_expression(x, target_r, target_potential))
    return best_expression

# Define target potential
target_r = np.linspace(0.9, 2.5, 100)
target_potential = 4 * 1.0 * ((1.0 / target_r) ** 12 - (1.0 / target_r) ** 6)

# Run FunSearch
best_expression = funsearch(prompt, target_r, target_potential)
print("Best expression:", best_expression)