import numpy as np
import random
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.optimize import minimize

# Load the CodeGen model and tokenizer
# checkpoint = "Salesforce/codegen-350M-mono"
checkpoint = "gpt2"
model = AutoModelForCausalLM.from_pretrained(checkpoint)
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

# Set the pad_token to the eos_token
tokenizer.pad_token = tokenizer.eos_token

# Define the prompt
prompt = """
def interatomic_potential(r,epsilon,sigma):
    
"""

# Predefined mathematical expressions
predefined_expressions = [
    "return 4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)",  # True Lennard-Jones potential
    "return epsilon * (sigma / r)",                                 # Simple inverse relationship
    "return epsilon * (sigma / r) ** 2",                            # Inverse square relationship
    "return epsilon * np.sin(sigma * r)",                           # Sine function
    "return epsilon * np.exp(-sigma * r)",                          # Exponential decay
    "return epsilon * (sigma / r) ** 6",                            # Only the attractive term
    "return epsilon * (sigma / r) ** 12",                           # Only the repulsive term
    "return epsilon * (1 / (1 + np.exp(-sigma * r)))",              # Sigmoid function
]

# Generate candidate expressions using the LLM and predefined expressions
def generate_candidate_expressions(prompt, num_candidates=10):
    # Generate expressions using the LLM
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
    outputs = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=50,
        num_return_sequences=num_candidates,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.8,  # Increase temperature for more diversity
        pad_token_id=tokenizer.eos_token_id
    )
    llm_candidates = [tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
    
    # Combine LLM-generated candidates with predefined expressions
    candidates = predefined_expressions + llm_candidates
    
    # Ensure we return exactly `num_candidates` expressions
    return candidates[:num_candidates]


# Evaluate candidate expressions
def evaluate_expression(expression, target_r, target_potential):
    try:
        # Define local variables, including epsilon and sigma
        local_vars = {"r": target_r, "epsilon": None, "sigma": None, "np": np}
        
        # Execute the expression to define the function
        exec(expression, {}, local_vars)
        
        # Extract the function
        lennard_jones_func = local_vars["interatomic_potential"]
        
        # Define a wrapper function to compute MSE for given epsilon and sigma
        def compute_mse(params):
            epsilon, sigma = params
            predicted_potential = lennard_jones_func(target_r, epsilon, sigma)
            mse = np.sum((predicted_potential - target_potential) ** 2)
            return mse
        
        # Optimize epsilon and sigma using scipy.optimize.minimize
        initial_guess = [1.0, 1.0]  # Initial guess for epsilon and sigma
        bounds = [(0.1, 10.0), (0.1, 10.0)]  # Bounds for epsilon and sigma
        result = minimize(compute_mse, initial_guess, bounds=bounds)
        
        # Return the best MSE and the optimized epsilon and sigma
        return result.fun, result.x[0], result.x[1]
    except:
        # Return infinity for invalid expressions
        return float("inf"), None, None

# Mutate a candidate expression
def mutate_expression(expression, epsilon, sigma):
    # Mutate the expression
    if random.random() < 0.5:
        if "4" in expression:
            expression = expression.replace("4", str(random.uniform(2, 6)))
        elif "12" in expression:
            expression = expression.replace("12", str(random.randint(6, 18)))
        elif "6" in expression:
            expression = expression.replace("6", str(random.randint(3, 9)))
    else:
        if "**" in expression:
            expression = expression.replace("**", "*")
        elif "*" in expression:
            expression = expression.replace("*", "/")
    
    # Mutate epsilon and sigma
    epsilon = epsilon * random.uniform(0.8, 1.2)  # Small random change
    sigma = sigma * random.uniform(0.8, 1.2)      # Small random change
    
    return expression, epsilon, sigma

# Crossover two expressions
def crossover_expressions(expr1, expr2):
    parts1 = expr1.split()
    parts2 = expr2.split()
    if len(parts1) > 2 and len(parts2) > 2:
        crossover_point = random.randint(1, min(len(parts1), len(parts2)) - 1)
        child = " ".join(parts1[:crossover_point] + parts2[crossover_point:])
        return child
    return expr1

# Island-based evolutionary algorithm
def island_based_funsearch(prompt, target_r, target_potential, num_islands=4, num_generations=10, population_size=20, migration_interval=3, migration_size=2):
    # Initialize islands with expressions, epsilon, and sigma
    islands = [
        [(expr, random.uniform(0.1, 10.0), random.uniform(0.1, 10.0)) for expr in generate_candidate_expressions(prompt, num_candidates=population_size)]
        for _ in range(num_islands)
    ]
    
    database = []  # Shared database of best solutions
    
    for generation in range(num_generations):
        print(f"Generation {generation + 1}/{num_generations}")
        
        # Evolve each island
        for i in range(num_islands):
            # Evaluate population
            fitnesses = [evaluate_expression(expr, target_r, target_potential) for expr, epsilon, sigma in islands[i]]
            
            # Select the best candidates
            sorted_population = [x for _, x in sorted(zip(fitnesses, islands[i]))]
            islands[i] = sorted_population[:population_size // 2]
            
            # Generate new candidates using mutation and crossover
            new_population = []
            for _ in range(population_size // 2):
                # Select two parents using tournament selection
                parent1 = min(random.choices(list(zip(islands[i], fitnesses)), k=3), key=lambda x: x[1])[0]
                parent2 = min(random.choices(list(zip(islands[i], fitnesses)), k=3), key=lambda x: x[1])[0]
                
                # Perform crossover and mutation
                child_expr = crossover_expressions(parent1[0], parent2[0])
                child_expr, child_epsilon, child_sigma = mutate_expression(child_expr, (parent1[1] + parent2[1]) / 2, (parent1[2] + parent2[2]) / 2)
                
                new_population.append((child_expr, child_epsilon, child_sigma))
            
            # Add new candidates to the population
            islands[i] += new_population
        
        # Migration between islands
        if generation % migration_interval == 0:
            print("Performing migration...")
            for i in range(num_islands):
                emigrants = islands[i][:migration_size]
                next_island = (i + 1) % num_islands
                islands[next_island].extend(emigrants)
                islands[next_island] = islands[next_island][:population_size]
        
        # Update the shared database with the best solutions
        for i in range(num_islands):
            best_expr, best_epsilon, best_sigma = islands[i][0]
            database.append((best_expr, best_epsilon, best_sigma))
    
    # Return the best expression, epsilon, and sigma from the database
    best_expr, best_epsilon, best_sigma = min(database, key=lambda x: evaluate_expression(x[0], target_r, target_potential)[0])
    return best_expr, best_epsilon, best_sigma

# Define target potential
target_r = np.linspace(0.9, 2.5, 100)
target_potential = 4 * 1.0 * ((1.0 / target_r) ** 12 - (1.0 / target_r) ** 6)

# Run Island-Based FunSearch
best_expr, best_epsilon, best_sigma = island_based_funsearch(
    prompt, target_r, target_potential,
    num_islands=4, num_generations=10, population_size=100, migration_interval=3, migration_size=2
)
print("Final best expression:", best_expr)
print("Optimized epsilon:", best_epsilon)
print("Optimized sigma:", best_sigma)