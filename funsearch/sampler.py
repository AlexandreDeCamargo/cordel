"""Sampler: queries an LLM (Ollama or vLLM) and feeds results to the evaluator."""
import json
import re
import urllib.request
import urllib.error
from collections.abc import Collection, Sequence

import numpy as np

from funsearch import evaluator as evaluator_lib
from funsearch import programs_database


# ---------------------------------------------------------------------------
# Output cleaning
# ---------------------------------------------------------------------------

def _clean_llm_output(text: str) -> str:
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    fences = re.findall(r'```(?:python|py)?\s*\n(.*?)```', text, flags=re.DOTALL)
    if fences:
        return fences[-1].strip()
    text = re.sub(r'^```[a-zA-Z]*\s*$', '', text, flags=re.MULTILINE)
    return text.strip()


# ---------------------------------------------------------------------------
# LLM interface
# ---------------------------------------------------------------------------

class LLM:
    """Base interface for language models."""

    def __init__(self, samples_per_prompt: int) -> None:
        self._samples_per_prompt = samples_per_prompt

    def _draw_sample(self, prompt: str) -> str:
        raise NotImplementedError

    def draw_samples(self, prompt: str) -> Collection[str]:
        """Returns `samples_per_prompt` independently generated continuations."""
        return [self._draw_sample(prompt) for _ in range(self._samples_per_prompt)]


class CodeLlamaLLM(LLM):
    """CodeLlama via a local Ollama installation (chat API).

    Quick-start:
        1. Install Ollama: https://ollama.com
        2. Pull the model: ollama pull codellama
        3. Ollama starts automatically; default URL is http://localhost:11434

    Uses /api/chat so instruct-tuned variants (the default :latest tag) work
    correctly.  The system prompt instructs the model to return only the
    4-space-indented function body, nothing else.
    """

    _SYSTEM_PROMPT = (
    "You are an expert in density functional theory. "
    "You will be shown Python code ending with an incomplete GGA exchange-correlation functional.\n\n"
    "Respond in TWO parts:\n"
    "1. First, in plain English prose (no code), explain the physical idea you want to try: "
    "which limit, which known functional inspires you, what gradient correction. Be concise (3-6 sentences).\n"
    "2. Then provide the function body inside a single ```python ... ``` fenced code block. "
    "Inside the fence, write ONLY executable Python statements (e.g. assignments and a `return`). "
    "Do NOT include the `def` line, do NOT include a docstring, do NOT include `#` comments inside the fence.\n\n"
    "Rules for the code inside the fence:\n"
    "- All numerical coefficients must come from params[0]..params[4]. Do not hardcode constants.\n"
    "- Use jnp (jax.numpy) operations only.\n"
    "- The body must produce a scalar value via `return ...`."
    )
    def __init__(
        self,
        samples_per_prompt: int,
        model: str = "codellama",
        host: str = "http://localhost:11434",
        temperature: float = 0.8,
        top_p: float = 0.95,
        num_predict: int = 256,
    ) -> None:
        super().__init__(samples_per_prompt)
        self._model = model
        self._chat_url = f"{host}/api/chat"
        self._temperature = temperature
        self._top_p = top_p
        self._num_predict = num_predict

    def _draw_sample(self, prompt: str) -> str:
        """Calls Ollama's /api/chat and returns the assistant reply."""
        payload = json.dumps({
            "model": self._model,
            "messages": [
                {"role": "system", "content": self._SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "top_p": self._top_p,
                "num_predict": self._num_predict,
            },
        }).encode()

        req = urllib.request.Request(
            self._chat_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
            raw = data.get("message", {}).get("content", "")
            print(f'\n{"-"*60}\n[LLM RAW RESPONSE]\n{"-"*60}\n{raw}\n{"-"*60}\n[END RAW]\n{"-"*60}')
            return self._clean(raw)
        except urllib.error.URLError as e:
            print(f"[CodeLlamaLLM] Ollama request failed: {e}")
            print("  Is Ollama running? Try: ollama serve")
            return ""
        except Exception as e:
            print(f"[CodeLlamaLLM] Unexpected error: {e}")
            return ""

    @staticmethod
    def _clean(text: str) -> str:
        return _clean_llm_output(text)


class VLLMLLMClass(LLM):
    """Any HuggingFace model loaded directly via vLLM (no server needed).

    Quick-start:
        pip install vllm
        # then just pass the model path or HF repo ID via --model
    """

    _SYSTEM_PROMPT = (
        "You are an expert Python programmer. "
        "You will be shown a Python program ending with an incomplete function. "
        "Write ONLY the body of that last function, indented with 4 spaces. "
        "Rules:\n"
        "  - Do NOT output the def line or the docstring.\n"
        "  - Do NOT include markdown fences, imports, or any explanation.\n"
        "  - Use the function's named parameters as the free coefficients. "
        "Do NOT hardcode numerical constants — every coefficient must come "
        "from one of the named function arguments.\n"
        "  - Output only valid Python statements, indented with 4 spaces."
    )

    def __init__(
        self,
        samples_per_prompt: int,
        model: str,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        repetition_penalty: float = 1.05,
        max_tokens: int = 256,
        tensor_parallel_size: int = 1,
        reasoning_effort: str | None = None,  # "low"/"medium"/"high" for reasoning models
        max_model_len: int = 4096,            # cap KV cache — 131k default OOMs on 80GB
        gpu_memory_utilization: float = 0.90,
    ) -> None:
        super().__init__(samples_per_prompt)
        try:
            from vllm import LLM as VLLMEngine, SamplingParams
        except ImportError:
            raise ImportError("vLLM not installed. Run: pip install vllm")

        self._reasoning_effort = reasoning_effort
        print(f"[VLLMLLMClass] Loading model: {model}  (this may take a minute…)")
        self._engine = VLLMEngine(
            model=model,
            tensor_parallel_size=tensor_parallel_size,
            dtype="bfloat16",
            enforce_eager=True,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
        )
        self._tokenizer = self._engine.get_tokenizer()
        self._sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            max_tokens=max_tokens,
            n=samples_per_prompt,   # generate all samples in one forward pass
        )

    def draw_samples(self, prompt: str) -> Collection[str]:
        """Batch all n samples in a single forward pass."""
        messages = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ]
        # apply_chat_template handles different model families automatically
        template_kwargs = dict(tokenize=False, add_generation_prompt=True)
        if self._reasoning_effort is not None:
            template_kwargs["reasoning_effort"] = self._reasoning_effort
        try:
            full_prompt = self._tokenizer.apply_chat_template(messages, **template_kwargs)
        except Exception:
            # fallback for models without a registered chat template
            full_prompt = f"{self._SYSTEM_PROMPT}\n\n{messages[-1]['content']}"
        outputs = self._engine.generate([full_prompt], self._sampling_params)
        return [self._clean(o.text) for o in outputs[0].outputs]

    @staticmethod
    def _clean(text: str) -> str:
        return _clean_llm_output(text)


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

class Sampler:
    """Continuously draws LLM samples and submits them for evaluation."""

    def __init__(
        self,
        database: programs_database.ProgramsDatabase,
        evaluators: Sequence[evaluator_lib.Evaluator],
        llm: LLM,
        max_samples: int | None = None,
    ) -> None:
        """
        Args:
            database: The programs database to query for prompts and register results.
            evaluators: Pool of evaluators; each sample is sent to a random one.
            llm: Language model used for code generation.
            max_samples: Stop after this many accepted samples (None = run forever).
        """
        self._database = database
        self._evaluators = evaluators
        self._llm = llm
        self._max_samples = max_samples
        self._sample_count = 0

    def sample(self, target_score: float | None = None) -> None:
        """Runs the sampling loop until a stopping condition is met.

        Stops when ANY of these conditions is true:
        - ``max_samples`` LLM calls have been made (if set).
        - The database best score reaches ``target_score`` (if set).
        - Neither limit is set → runs forever (Ctrl-C to stop).
        """
        while True:
            # --- stopping conditions ---
            if self._max_samples is not None and self._sample_count >= self._max_samples:
                print(f'\nReached max_samples={self._max_samples}. Stopping.')
                break
            if target_score is not None and self._database.best_score >= target_score:
                print(f'\nTarget score {target_score:+.6f} reached '
                      f'(best={self._database.best_score:+.6f}). Stopping.')
                break

            prompt = self._database.get_prompt()
            system_prompt = getattr(self._llm, '_SYSTEM_PROMPT', '(no system prompt)')
            print(f'\n{"="*60}\n[LLM SYSTEM — sample {self._sample_count}]\n{"="*60}')
            print(system_prompt)
            print(f'{"="*60}\n[LLM USER — sample {self._sample_count}]\n{"="*60}')
            print(prompt.code)
            print(f'{"="*60}')
            import os
            save_dir = os.environ.get('FUNSEARCH_SAVE_DIR', 'results_xc')
            os.makedirs(save_dir, exist_ok=True)
            with open(os.path.join(save_dir, 'prompts.log'), 'a') as f:
                f.write(f'\n{"="*60}\nSAMPLE {self._sample_count}\n{"="*60}\n')
                f.write(prompt.code)
                f.write(f'\n{"="*60}\n')
            raw_samples = self._llm.draw_samples(prompt.code)
            
            for i, raw in enumerate(raw_samples):
                with open(os.path.join(save_dir, 'prompts.log'), 'a') as f:
                    f.write(f'\n--- LLM RESPONSE {self._sample_count}_{i} ---\n')
                    f.write(raw if raw else '(empty)')
                    f.write(f'\n--- END RESPONSE ---\n')

            for raw in raw_samples:
                if not raw.strip():
                    print(f'  [sampler] SKIP: LLM returned empty response')
                    continue

                self._sample_count += 1
                chosen = np.random.choice(self._evaluators)
                chosen.analyse(raw, prompt.island_id, prompt.version_generated)

                # Re-check after each individual sample.
                if self._max_samples is not None and self._sample_count >= self._max_samples:
                    return
                if target_score is not None and self._database.best_score >= target_score:
                    print(f'\nTarget score {target_score:+.6f} reached '
                          f'(best={self._database.best_score:+.6f}). Stopping.')
                    return
