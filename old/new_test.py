import numpy as np
import random
import re
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load the CodeGen model and tokenizer
checkpoint = "Salesforce/codegen-350M-mono"
model = AutoModelForCausalLM.from_pretrained(checkpoint)
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

# Set the pad_token to the eos_token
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
        temperature=0.8,  # Increase temperature for more diversity
        pad_token_id=tokenizer.eos_token_id
    )
    candidates = [tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
    return candidates

# Extract the `lennard_jones_potential` function from the generated code
def extract_function(code):
    """
    Extract the `lennard_jones_potential` function from the generated code.
    """
    # Use regex to find the function definition and its body
    match = re.search(
        r"def lennard_jones_potential\(r, epsilon, sigma\):.*?(return.*?)(?=\n\S|\Z)",
        code,
        re.DOTALL,
    )
    if match:
        # Extract the function definition and return statement
        function_def = match.group(0).strip()
        return function_def
    return None  # Return None if no valid function is found

# Evaluate candidate expressions
def evaluate_expression(expression, target_r, target_potential):
    try:
        local_vars = {"r": target_r, "epsilon": 1.0, "sigma": 1.0}
        exec(expression, {}, local_vars)
        predicted_potential = local_vars["lennard_jones_potential"](target_r, 1.0, 1.0)
        
        # Normalize the predicted potential
        epsilon = local_vars["epsilon"]
        sigma = local_vars["sigma"]
        normalized_r = target_r / sigma
        normalized_potential = predicted_potential / epsilon
        
        # Compute the mean squared error between the normalized potentials
        mse = np.sum((normalized_potential - target_potential) ** 2)
        return mse
    except:
        return float("inf")  # Return infinity for invalid expressions

# Mutate a candidate expression
def mutate_expression(expression):
    if random.random() < 0.5:
        if "4" in expression:
            return expression.replace("4", str(random.uniform(2, 6)))
        elif "12" in expression:
            return expression.replace("12", str(random.randint(6, 18)))
        elif "6" in expression:
            return expression.replace("6", str(random.randint(3, 9)))
    else:
        if "**" in expression:
            return expression.replace("**", "*")
        elif "*" in expression:
            return expression.replace("*", "/")
    return expression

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
    # Initialize islands
    islands = [generate_candidate_expressions(prompt, num_candidates=population_size) for _ in range(num_islands)]
    database = []  # Shared database of best solutions
    
    for generation in range(num_generations):
        print(f"Generation {generation + 1}/{num_generations}")
        
        # Evolve each island
        for i in range(num_islands):
            # Evaluate population
            fitnesses = [evaluate_expression(expr, target_r, target_potential) for expr in islands[i]]
            
            # Select the best candidates
            sorted_population = [x for _, x in sorted(zip(fitnesses, islands[i]))]
            islands[i] = sorted_population[:population_size // 2]
            
            # Print the best candidate in this island
            best_fitness = fitnesses[np.argmin(fitnesses)]
            best_expression = islands[i][0]
            print(f"Island {i + 1} - Best fitness: {best_fitness}")
            print(f"Island {i + 1} - Best expression: {best_expression}")
            
            # Generate new candidates using mutation and crossover
            new_population = []
            for _ in range(population_size // 2):
                # Select two parents using tournament selection
                parent1 = min(random.choices(list(zip(islands[i], fitnesses)), k=3), key=lambda x: x[1])[0]
                parent2 = min(random.choices(list(zip(islands[i], fitnesses)), k=3), key=lambda x: x[1])[0]
                
                # Perform crossover
                child = crossover_expressions(parent1, parent2)
                
                # Mutate the child
                child = mutate_expression(child)
                
                new_population.append(child)
            
            # Add new candidates to the population
            islands[i] += new_population
        
        # Migration between islands
        if generation % migration_interval == 0:
            print("Performing migration...")
            for i in range(num_islands):
                # Select the best individuals to migrate
                emigrants = islands[i][:migration_size]
                # Send emigrants to the next island (circular migration)
                next_island = (i + 1) % num_islands
                islands[next_island].extend(emigrants)
                # Remove the worst individuals to maintain population size
                islands[next_island] = islands[next_island][:population_size]
        
        # Update the shared database with the best solutions
        for i in range(num_islands):
            best_expression = islands[i][0]
            database.append(best_expression)
    
    # Return the best expression from the database
    best_expression = min(database, key=lambda x: evaluate_expression(x, target_r, target_potential))
    return best_expression

# Define target potential
target_r = np.linspace(0.9, 2.5, 100)
target_potential = 4 * 1.0 * ((1.0 / target_r) ** 12 - (1.0 / target_r) ** 6)

# Run Island-Based FunSearch
best_expression = island_based_funsearch(
    prompt, target_r, target_potential,
    num_islands=20, num_generations=20, population_size=500, migration_interval=50, migration_size=50
)
print("Final best expression:", best_expression)