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

import logging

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
#             'Follow the structure of the potential function', 
#             'Test different configurations of r, like 1/r'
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
#         print(self.tokenizer.decode(generated, skip_special_tokens=True).strip())
#         return self.tokenizer.decode(generated, skip_special_tokens=True).strip()



# class Sampler:
#     def __init__(self, database, evaluators, samples_per_prompt, max_sample_nums=None):
#         self._database = database
#         self._evaluators = evaluators
#         self._llm = GPT2_LLM(samples_per_prompt)
#         self._max_sample_nums = max_sample_nums

#     def sample(self, **kwargs):
#         # print( self._max_sample_nums)
#         while True:
#             prompt = self._database.get_prompt()
#             # print(prompt)
#             samples = self._llm.draw_samples(prompt.code)
#             # print(samples)
#             for sample in samples:
#                 # Validate we have a complete function
#                 if not sample.strip().startswith('def '):
#                     # print(f"Discarding invalid sample:\n{sample[:200]}...")
#                     continue
                
#                 # For initial registration (body only)
#                 if prompt.version_generated is None:
#                     # Extract just the body
#                     lines = sample.split('\n')
#                     body = '\n'.join(lines[1:]).strip()  # Skip 'def' line
#                     sample_to_analyse = body
#                 else:
#                     # For evolutionary improvements (full function)
#                     sample_to_analyse = sample
#                 chosen_evaluator = np.random.choice(self._evaluators)
#                 chosen_evaluator.analyse(
#                     sample_to_analyse,
#                     prompt.island_id,
#                     prompt.version_generated,
#                     **kwargs
#                 )
                
#                 if self._max_sample_nums >= self._max_sample_nums:
#                     return


def _trim_preface_of_body(sample: str) -> str:
    """Trim the redundant descriptions/symbols/'def' declaration before the function body."""
    lines = sample.splitlines()
    func_body_lineno = 0
    find_def_declaration = False
    for lineno, line in enumerate(lines):
        if line[:3] == 'def':
            func_body_lineno = lineno
            find_def_declaration = True
            break
    if find_def_declaration:
        code = ''
        for line in lines[func_body_lineno + 1:]:
            code += line + '\n'
        return code
    return sample

class LocalLLM(sampler.LLM):
    """Ollama-powered local LLM for code generation."""
    
    def __init__(self, samples_per_prompt: int, batch_inference: bool = False, trim=True) -> None:
        super().__init__(samples_per_prompt)
        self._ollama_url = "http://localhost:11434/api/generate"  # Ollama's default endpoint
        self._model = "codellama"  # Use "codellama" for better code generation
        self._trim = trim
        self._batch_inference = batch_inference  # Ollama doesn't support batch inference natively
        self.additional_prompt = ('Complete a different Pyhton function.'
                                  'Only output the Python code, no descriptions.'
                                  'Be creative, test for example 1/r functions.'
                    
                             
        )
        

    def draw_samples(self, prompt: str) -> Collection[str]:
        """Generate samples using Ollama."""
        all_samples = []
        # print('a')
        # print('prompt',prompt)
        enhanced_prompt = f"{prompt}\n{self.additional_prompt}"
        # enhanced_prompt = '\n'.join([prompt, self._additional_prompt])
        # print('enhanced_prompt',enhanced_prompt)
        # assert 0 
        # print()
        for _ in range(self._samples_per_prompt):
            try:
                response = self._do_request(enhanced_prompt)
                if self._trim:
                    response = _trim_preface_of_body(response)
                    # print('response',response)
                all_samples.append(response)
            except Exception as e:
                print(f"Ollama error: {e}")
                continue
        # print(all_samples)
        # assert 0 
        return all_samples

    def _do_request(self, prompt: str) -> str:
        """Send a request to Ollama's API."""
        data = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.7,  # Control creativity
                "max_tokens": 150,    # Limit response length
            }
        }
       
        response = requests.post(
            self._ollama_url,
            headers={"Content-Type": "application/json"},
            data=json.dumps(data),
            timeout=60 # Give it time to generate
        )
        response.raise_for_status()
        return response.json()["response"]
class LLM(sampler.LLM):
    """GPT-2 Language model with similar interface to LocalLLM."""

    def __init__(self, samples_per_prompt: int, batch_inference: bool = True, trim: bool = True,
                 model_name: str = "gpt2", device: str = None):
        """
        Args:
            samples_per_prompt: Number of samples to generate per prompt
            batch_inference: Whether to generate samples in a single batch
            trim: Whether to trim function signatures and descriptions
            model_name: GPT-2 model variant (gpt2, gpt2-medium, etc.)
            device: Device to run on (cuda/cpu), auto-detects if None
        """
        self._samples_per_prompt = samples_per_prompt
        self._batch_inference = batch_inference
        self._trim = trim
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load tokenizer and model
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name).to(self._device)
        
        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self._additional_prompt = ('Only output the Python code, no descriptions.')

    def draw_samples(self, prompt: str) -> Collection[str]:
        """Generate multiple continuations of the prompt."""
        prompt = prompt.strip('\n').strip()
        
        full_prompt = f"{self._additional_prompt}\n{prompt}"
        
        # Tokenize the input
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self._device)
        
        # Generate samples
        with torch.no_grad():
            if self._batch_inference:
                # Generate all samples in one batch
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=200,
                    do_sample=True,
                    temperature=0.7,
                    top_k=50,
                    top_p=0.95,
                    num_return_sequences=self._samples_per_prompt,
                    pad_token_id=self.tokenizer.eos_token_id
                )
                samples = [self.tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
            else:
                # Generate samples one by one
                samples = []
                for _ in range(self._samples_per_prompt):
                    output = self.model.generate(
                        **inputs,
                        max_new_tokens=200,
                        do_sample=True,
                        temperature=0.7,
                        top_k=50,
                        top_p=0.95,
                        num_return_sequences=1,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                    samples.append(self.tokenizer.decode(output[0], skip_special_tokens=True))
        
        # Remove the original prompt from each sample
        samples = [sample[len(prompt):] for sample in samples]
        
        # Trim samples if needed
        if self._trim:
            samples = [_trim_preface_of_body(sample) for sample in samples]
        
        # print('samples',samples)
        # assert 0 
        return samples



class Sampler:
    """Node that samples program continuations and sends them for analysis."""
    _global_samples_nums: int = 1

    def __init__(
        self,
        database: programs_database.ProgramsDatabase,
        evaluators: Sequence[evaluator.Evaluator],
        samples_per_prompt: int,
        max_sample_nums: int | None = None,
        model_name: str = "gpt2",
    ) -> None:
        self._database = database
        self._evaluators = evaluators
        self._llm = LocalLLM(samples_per_prompt)
        self._max_sample_nums = max_sample_nums
        # self._llm = LLM(samples_per_prompt,model_name)

    def sample(self,**kwargs):
        """Continuously gets prompts, samples programs, sends them for analysis."""
        while True:
            # print('max_sample',self._max_sample_nums)
            if self._max_sample_nums and self.__class__._global_samples_nums >= self._max_sample_nums:
                        break
            try:
                prompt = self._database.get_prompt()
                samples = self._llm.draw_samples(prompt.code)
                #   print('prompt',prompt)
                #   print('samples',samples)
                #   assert 0 
                # This loop can be executed in parallel on remote evaluator machines.
                for sample in samples:
                    self._global_sample_nums_plus_one()
                    # print(sample)
                    # assert 0 
                    chosen_evaluator = np.random.choice(self._evaluators) 
                    chosen_evaluator.analyse(
                        sample, prompt.island_id, prompt.version_generated, **kwargs)
            except:
                continue    
    
    def _get_global_sample_nums(self) -> int:
        return self.__class__._global_samples_nums

    def set_global_sample_nums(self, num):
        self.__class__._global_samples_nums = num

    def _global_sample_nums_plus_one(self):
        self.__class__._global_samples_nums += 1