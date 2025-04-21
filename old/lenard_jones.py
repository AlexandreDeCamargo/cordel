from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Load pre-trained GPT-2 model and tokenizer
model_name = "gpt2"  # You can also use "gpt-neo" or other models
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

# Define the prompt
prompt = """
def lennard_jones_potential(r, epsilon, sigma):
    \"\"\"Lennard-Jones potential\"\"\"
"""

# Tokenize the prompt
inputs = tokenizer(prompt, return_tensors="pt")

# Generate the code
output_length = 50  # Adjust this to control the length of the generated code
outputs = model.generate(
    inputs.input_ids,
    attention_mask=inputs.attention_mask,
    max_length=len(inputs.input_ids[0]) + output_length,
    num_return_sequences=1,
    no_repeat_ngram_size=2,
    do_sample=True,
    top_k=50,
    top_p=0.95,
    temperature=0.7,
    pad_token_id=tokenizer.eos_token_id
)

# Decode the generated code
generated_code = tokenizer.decode(outputs[0], skip_special_tokens=True)

# Print the generated code
print(generated_code)