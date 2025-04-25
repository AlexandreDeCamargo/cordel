# Copyright 2023 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Class for sampling new programs."""
from collections.abc import Collection, Sequence
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import evaluator
import programs_database

import time
import json
import multiprocessing
from typing import Collection, Any
import http.client
import sampler

import requests

# import os
# import warnings
# from transformers.utils.logging import set_verbosity_error

# # Disable warnings
# os.environ["TOKENIZERS_PARALLELISM"] = "false"
# os.environ["MallocStackLogging"] = "0"  # macOS only
# set_verbosity_error()
# warnings.filterwarnings("ignore")


class LLM:
  """Language model that predicts continuation of provided source code."""

  def __init__(self, samples_per_prompt: int) -> None:
    self._samples_per_prompt = samples_per_prompt

  def _draw_sample(self, prompt: str) -> str:
    """Returns a predicted continuation of `prompt`."""
    raise NotImplementedError('Must provide a language model.')

  def draw_samples(self, prompt: str) -> Collection[str]:
    """Returns multiple predicted continuations of `prompt`."""
    return [self._draw_sample(prompt) for _ in range(self._samples_per_prompt)]
  
class LiteLLM(LLM):
    """Memory-efficient LLM wrapper"""
    
    def __init__(self, samples_per_prompt: int, model_name: str = "distilgpt2"):
        super().__init__(samples_per_prompt)
        
        # Load with memory-saving settings
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,  # Use half precision
            low_cpu_mem_usage=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Offload to CPU if no GPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            self.model = self.model.to(torch.float32)  # CPU works better with full precision
        self.model = self.model.to(self.device)
    
    def _draw_sample(self, prompt: str, max_length: int = 100) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():  # Reduces memory usage
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                do_sample=True,
                temperature=0.7,
                top_k=50,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)[len(prompt):]
    
# class GPT2_LLM(LLM):
#     """LLM implementation using GPT-2 for code generation with enhanced prompting."""
    
#     def __init__(self, samples_per_prompt: int, model_name: str = "gpt2"):
#         super().__init__(samples_per_prompt)
#         self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
#         self.model = GPT2LMHeadModel.from_pretrained(model_name)
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         self.model.to(self.device)
#         self.tokenizer.pad_token = self.tokenizer.eos_token
#         self.additional_prompt = (
#             ' Complete a different and more complex Python function. '
#             'Be creative and include multiple if-else conditions and for-loops in the logic. '
#             'Only output the Python code, no descriptions.'
#         )

#     def _draw_sample(self, prompt: str, max_new_tokens: int = 200) -> str:
#         """Generates code continuation with enhanced prompting."""
#         # Combine original prompt with additional instructions
#         enhanced_prompt = f"{prompt}{self.additional_prompt}\n\n"
        
#         inputs = self.tokenizer(enhanced_prompt, 
#                               return_tensors="pt", 
#                               truncation=True, 
#                               max_length=1024,  # Adjust based on model limits
#                               padding=True).to(self.device)
        
#         outputs = self.model.generate(
#             **inputs,
#             max_new_tokens=max_new_tokens,
#             do_sample=True,
#             temperature=0.7,
#             top_k=50,
#             top_p=0.9,
#             num_return_sequences=1,
#             pad_token_id=self.tokenizer.eos_token_id,
#             eos_token_id=self.tokenizer.eos_token_id,
#         )
        
#         # Extract only the new generated portion
#         generated = outputs[0][inputs.input_ids.shape[1]:]
#         print(outputs)
#         assert 0 
#         return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

# def _trim_preface_of_body(sample: str) -> str:
#     """Trim the redundant descriptions/symbols/'def' declaration before the function body.
#     Please see my comments in sampler.LLM (in sampler.py).
#     Since the LLM used in this file is not a pure code completion LLM, this trim function is required.

#     -Example sample (function & description generated by LLM):
#     -------------------------------------
#     This is the optimized function ...
#     def priority_v2(...) -> ...:
#         return ...
#     This function aims to ...
#     -------------------------------------
#     -This function removes the description above the function's signature, and the function's signature.
#     -The indent of the code is preserved.
#     -Return of this function:
#     -------------------------------------
#         return ...
#     This function aims to ...
#     -------------------------------------
#     """
#     lines = sample.splitlines()
#     func_body_lineno = 0
#     find_def_declaration = False
#     for lineno, line in enumerate(lines):
#         # find the first 'def' statement in the given code
#         if line[:3] == 'def':
#             func_body_lineno = lineno
#             find_def_declaration = True
#             break
#     if find_def_declaration:
#         code = ''
#         for line in lines[func_body_lineno + 1:]:
#             code += line + '\n'
#         return code
#     return sample
# class LocalLLM(sampler.LLM):
#     def __init__(self, samples_per_prompt: int, model_name: str = "Salesforce/codegen-350M-mono"):
#         super().__init__(samples_per_prompt)
#         self._model_name = model_name
        
#         # Improved prompt template
#         self._system_prompt = (
#             "You are a Python coding assistant. Complete the function while keeping:\n"
#             "1. The EXACT same function signature\n"
#             "2. The same parameter names\n"
#             "3. Only output the completed function, no explanations\n"
#             "4. Maintain all docstrings\n\n"
#             "Here is the function to complete:\n"
#         )
        
#         # Load model and tokenizer
#         self._device = "cuda" if torch.cuda.is_available() else "cpu"
#         self._tokenizer = AutoTokenizer.from_pretrained(model_name)
#         self._model = AutoModelForCausalLM.from_pretrained(model_name).to(self._device)
        
#         # Set generation parameters
#         self._gen_config = {
#             "max_new_tokens": 256,
#             "temperature": 0.7,
#             "top_p": 0.9,
#             "do_sample": True,
#             "pad_token_id": self._tokenizer.eos_token_id,
#             "eos_token_id": self._tokenizer.eos_token_id,
#         }

#     def draw_samples(self, prompt: str) -> list[str]:
#         # Ensure we have a complete function header
#         if not prompt.strip().endswith('):'):
#             prompt = prompt + '\n\ndef potential(r):\n    """Implementation"""\n'
        
#         full_prompt = f"{self._system_prompt}{prompt}\n"
        
#         # Generate completions
#         inputs = self._tokenizer(full_prompt, return_tensors="pt").to(self._device)
#         outputs = self._model.generate(
#             **inputs,
#             num_return_sequences=self._samples_per_prompt,
#             **self._gen_config
#         )
        
#         # Process outputs
#         samples = []
#         for output in outputs:
#             text = self._tokenizer.decode(output, skip_special_tokens=True)
            
#             # Extract just the function portion
#             if 'def ' in text:
#                 func_text = text[text.index('def '):]
#                 # Clean up any trailing text after function
#                 func_text = func_text.split('\n\n')[0]
#                 samples.append(func_text)
        
#         # Validation
#         valid_samples = []
#         for sample in samples:
#             if (sample.strip().startswith('def ') and 
#                 '\n' in sample and  # Has at least one line break
#                 sample.count('def ') == 1):  # Only one function
#                 valid_samples.append(sample)
#             else:
#                 print(f"Discarding invalid sample:\n{sample[:200]}...")
        
#         return valid_samples
# class LocalLLM(sampler.LLM):
#     def __init__(self, samples_per_prompt: int, model_name: str = "Salesforce/codegen-350M-mono", trim: bool = True):
#         super().__init__(samples_per_prompt)
#         self._model_name = model_name
#         self._trim = trim
#         self._additional_prompt = (
#             "For all the def potential write return r**4" 
#         )
        
#         # Load model and tokenizer
#         self._device = "cuda" if torch.cuda.is_available() else "cpu"
#         self._tokenizer = AutoTokenizer.from_pretrained(model_name)
#         self._model = AutoModelForCausalLM.from_pretrained(model_name).to(self._device)

#     def draw_samples(self, prompt: str) -> list[str]:
#         # Ensure the prompt ends with a function header
#         # if not prompt.strip().endswith('):'):
#         #     prompt = prompt + '\n\ndef potential(r):\n    """Implementation"""\n'
        
#         # full_prompt = f"{prompt}\n{self._additional_prompt}"

#         versions = [line for line in prompt.split('\n') if line.startswith(f'def {self._function_to_evolve}_v')]
#         latest_version = versions[-1].split('(')[0][4:] if versions else self._function_to_evolve
        
#         # Force the LLM to implement only the latest version
#         full_prompt = f"{prompt}\n\n# Implement ONLY {latest_version} with improvements:\n"
        
#         # Generation with stricter parameters
#         outputs = self._model.generate(
#             **self._tokenizer(full_prompt, return_tensors="pt").to(self._device),
#             max_new_tokens=256,
#             num_return_sequences=self._samples_per_prompt,
#             temperature=0.7,
#             top_p=0.9,
#             do_sample=True,
#             pad_token_id=self._tokenizer.eos_token_id,
#             eos_token_id=self._tokenizer.eos_token_id,
#         )
#         # print('outputs',outputs)
#         # Post-processing

#         samples = []
#         for output in outputs:
#             text = self._tokenizer.decode(output, skip_special_tokens=True)
#             if f'def {latest_version}' in text:
#                 samples.append(text[text.index(f'def {latest_version}'):text.find('\n\n')])
#         print('samples',samples)
#         return samples
        # samples = []
        # for output in outputs:
        #     text = self._tokenizer.decode(output, skip_special_tokens=True)
        #     print('text',text)
        #     # Extract only the function definition
        #     if 'def ' in text:
        #         text = text[text.index('def '):]
        #         if '\n\n' in text:
        #             text = text[:text.index('\n\n')]
        #         samples.append(text)
        # print('samples',samples)
        # return samples
def _trim_preface_of_body(sample: str) -> str:
    """Trim everything except the function body."""
    lines = sample.splitlines()
    func_body_lineno = 0
    for lineno, line in enumerate(lines):
        if line.startswith('def '):
            func_body_lineno = lineno
            break
    # Return everything after the function declaration
    return '\n'.join(lines[func_body_lineno+1:]) if func_body_lineno else sample

class LocalLLM(sampler.LLM):
    def __init__(self, samples_per_prompt: int, model_name: str = "Salesforce/codegen-350M-mono", trim: bool = True):
        super().__init__(samples_per_prompt)
        self._model_name = model_name
        self._trim = trim
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(model_name).to(self._device)
        self._additional_prompt = (
            "Complete the Python function. "
            "Make actual improvements to the mathematical formula. "
            "Keep the same function signature. "
            "Only output the complete function code."
        )

    def draw_samples(self, prompt: str) -> Collection[str]:
        """Generate implementations based on the prompt."""
        # Find the last function definition in the prompt
        def_lines = [line for line in prompt.split('\n') if line.startswith('def ')]
        if not def_lines:
            return []
            
        last_func = def_lines[-1]
        func_name = last_func.split('(')[0][4:]  # Extract function name
        
        # Isolate the function header we want to implement
        header_start = prompt.rfind(last_func)
        header_end = prompt.find('):', header_start) + 2
        clean_prompt = prompt[header_start:header_end] + "\n    \"\"\"Implementation\"\"\"\n"
        
        full_prompt = f"{clean_prompt}\n{self._additional_prompt}"
        
        # Generate with the model
        inputs = self._tokenizer(full_prompt, return_tensors="pt").to(self._device)
        
        outputs = self._model.generate(
            **inputs,
            max_new_tokens=256,
            num_return_sequences=self._samples_per_prompt,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=self._tokenizer.eos_token_id,
            eos_token_id=self._tokenizer.eos_token_id,
        )
        
        # Process samples
        samples = []
        for output in outputs:
            text = self._tokenizer.decode(output, skip_special_tokens=True)
            
            if f'def {func_name}' in text:
                # Extract just the complete function
                func_text = text[text.index(f'def {func_name}'):]
                if '\n\n' in func_text:
                    func_text = func_text[:func_text.index('\n\n')]
                
                if self._trim:
                    samples.append(_trim_preface_of_body(func_text))
                else:
                    samples.append(func_text)
        print(samples)
        assert 0 
        return samples


# class Sampler:
#     """Node that samples program continuations and sends them for analysis."""
#     _global_sample_num = 0  # Class variable to track samples across all instances

#     def __init__(
#         self,
#         database: programs_database.ProgramsDatabase,
#         evaluators: Sequence[evaluator.Evaluator],
#         samples_per_prompt: int,
#         max_sample_nums: int,  # Add max sample limit
#     ) -> None:
#         self._database = database
#         self._evaluators = evaluators
#         self._llm = LocalLLM(samples_per_prompt)
#         self._max_sample_nums = max_sample_nums

#     def sample(self, **kwargs):
#         while True:
#             if self._max_sample_nums and self._global_sample_num >= self._max_sample_nums:
#                 break
                
#             prompt = self._database.get_prompt()
#             samples = self._llm.draw_samples(prompt.code)
            
#             for sample in samples:
#                 # Validate sample structure
#                 if not sample.strip().startswith('def '):
#                     print(f"Skipping malformed sample:\n{sample[:200]}...")
#                     continue
                    
#                 self.__class__._global_sample_num += 1
#                 chosen_evaluator = np.random.choice(self._evaluators)
#                 chosen_evaluator.analyse(
#                     sample,
#                     prompt.island_id,
#                     prompt.version_generated,
#                     **kwargs
#                 )
                
#                 if self._max_sample_nums and self._global_sample_num >= self._max_sample_nums:
#                     return

class Sampler:
    def __init__(self, database, evaluators, samples_per_prompt, max_sample_nums=None):
        self._database = database
        self._evaluators = evaluators
        self._llm = LocalLLM(samples_per_prompt)
        self._max_sample_nums = max_sample_nums

    def sample(self, **kwargs):
        # print( self._max_sample_nums)
        while True:
            prompt = self._database.get_prompt()
            # print(prompt)
            samples = self._llm.draw_samples(prompt.code)
            # print(samples)
            for sample in samples:
                # Validate we have a complete function
                if not sample.strip().startswith('def '):
                    print(f"Discarding invalid sample:\n{sample[:200]}...")
                    continue
                
                # For initial registration (body only)
                if prompt.version_generated is None:
                    # Extract just the body
                    lines = sample.split('\n')
                    body = '\n'.join(lines[1:]).strip()  # Skip 'def' line
                    sample_to_analyse = body
                else:
                    # For evolutionary improvements (full function)
                    sample_to_analyse = sample
                chosen_evaluator = np.random.choice(self._evaluators)
                chosen_evaluator.analyse(
                    sample_to_analyse,
                    prompt.island_id,
                    prompt.version_generated,
                    **kwargs
                )
                
                if self._max_sample_nums >= self._max_sample_nums:
                    return

    