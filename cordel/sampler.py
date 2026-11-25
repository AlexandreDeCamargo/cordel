"""Sampler: queries an LLM (Ollama or vLLM) and feeds results to the evaluator."""
import json
import re
import textwrap
import urllib.request
import urllib.error
from collections.abc import Collection, Sequence

import numpy as np

from cordel import evaluator as evaluator_lib
from cordel import programs_database


# ---------------------------------------------------------------------------
# Output cleaning
# ---------------------------------------------------------------------------

def _clean_llm_output(text: str) -> str:
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = text.split('</think>')[-1]
    fences = re.findall(r'```(?:python|py)?\s*\n(.*?)```', text, flags=re.DOTALL)
    if fences:
        return textwrap.dedent(fences[-1]).strip()
    text = re.sub(r'^```[a-zA-Z]*\s*$', '', text, flags=re.MULTILINE)
    return text.strip()


_DSV4_BOS = '<｜begin▁of▁sentence｜>'
_DSV4_USER = '<｜User｜>'
_DSV4_ASSISTANT = '<｜Assistant｜>'


def _dsv4_prompt(system: str, user: str, thinking: bool) -> str:
    return (_DSV4_BOS + system + _DSV4_USER + user + _DSV4_ASSISTANT
            + ('<think>' if thinking else '</think>'))


def _dsv4_final(text: str) -> str:
    return text.split('</think>', 1)[-1].strip()


def _harmony_final(tokenizer, token_ids) -> str | None:
    ids = list(token_ids)
    channel = tokenizer.convert_tokens_to_ids('<|channel|>')
    message = tokenizer.convert_tokens_to_ids('<|message|>')
    for i in range(len(ids) - 1, -1, -1):
        if ids[i] != channel or message not in ids[i + 1:]:
            continue
        j = ids.index(message, i + 1)
        if tokenizer.decode(ids[i + 1:j]).strip() == 'final':
            return tokenizer.decode(ids[j + 1:], skip_special_tokens=True).strip()
    return None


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
        system_prompt: str | None = None,
        timeout: int = 600,
        no_thinking: bool = False,
    ) -> None:
        super().__init__(samples_per_prompt)
        self._model = model
        self._timeout = timeout
        self._no_thinking = no_thinking
        self._chat_url = f"{host}/api/chat"
        self._temperature = temperature
        self._top_p = top_p
        self._num_predict = num_predict
        if system_prompt is not None:
            self._SYSTEM_PROMPT = system_prompt

    def _draw_sample(self, prompt: str) -> str:
        """Calls Ollama's /api/chat and returns the assistant reply."""
        payload = json.dumps({
            "model": self._model,
            "messages": [
                {"role": "system", "content": self._SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            **({"think": False} if self._no_thinking else {}),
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
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read())
            raw = data.get("message", {}).get("content", "")
            print(f'\n{"-"*60}\n[LLM RAW RESPONSE]\n{"-"*60}\n{raw}\n{"-"*60}\n[END RAW]\n{"-"*60}')
            return raw
        except urllib.error.URLError as e:
            print(f"[CodeLlamaLLM] Ollama request failed: {e}")
            print("  Is Ollama running? Try: ollama serve")
            return ""
        except Exception as e:
            print(f"[CodeLlamaLLM] Unexpected error: {e}")
            return ""


class ClaudeLLM(LLM):

    _SYSTEM_PROMPT = CodeLlamaLLM._SYSTEM_PROMPT

    def __init__(
        self,
        samples_per_prompt: int,
        model: str = 'claude-opus-5',
        max_tokens: int = 16000,
        reasoning_effort: str | None = None,
        system_prompt: str | None = None,
    ) -> None:
        super().__init__(samples_per_prompt)
        import anthropic
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(max_retries=5)
        self._model = model
        self._max_tokens = max_tokens
        self._reasoning_effort = reasoning_effort
        self._tokens_in = 0
        self._tokens_out = 0
        if system_prompt is not None:
            self._SYSTEM_PROMPT = system_prompt

    def _draw_sample(self, prompt: str) -> str:
        anthropic = self._anthropic
        request = {
            'model': self._model,
            'max_tokens': self._max_tokens,
            'system': self._SYSTEM_PROMPT,
            'messages': [{'role': 'user', 'content': prompt}],
            'thinking': {'type': 'adaptive'},
            'betas': ['server-side-fallback-2026-07-01'],
            'extra_body': {'fallbacks': 'default'},
        }
        if self._reasoning_effort is not None:
            request['output_config'] = {'effort': self._reasoning_effort}
        try:
            response = self._client.beta.messages.create(**request)
        except (anthropic.BadRequestError, anthropic.AuthenticationError,
                anthropic.PermissionDeniedError, anthropic.NotFoundError):
            raise
        except anthropic.RateLimitError as e:
            print(f'[ClaudeLLM] rate limited after retries: {e}')
            return ''
        except anthropic.APIStatusError as e:
            print(f'[ClaudeLLM] API error {e.status_code}: {e}')
            return ''
        except anthropic.APIConnectionError as e:
            print(f'[ClaudeLLM] connection failed: {e}')
            return ''

        usage = response.usage
        self._tokens_in += usage.input_tokens
        self._tokens_out += usage.output_tokens
        print(f'  [claude] {response.model} stop={response.stop_reason} '
              f'tokens in={usage.input_tokens} out={usage.output_tokens} '
              f'(run total in={self._tokens_in} out={self._tokens_out})')
        if response.stop_reason == 'refusal':
            return ''
        raw = ''.join(block.text for block in response.content if block.type == 'text')
        print(f'\n{"-"*60}\n[LLM RAW RESPONSE]\n{"-"*60}\n{raw}\n{"-"*60}\n[END RAW]\n{"-"*60}')
        return raw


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
        dtype: str = 'bfloat16',
        enforce_eager: bool = True,
        expert_parallel: bool = False,
        kv_cache_dtype: str | None = None,
        system_prompt: str | None = None,
        no_thinking: bool = False,
    ) -> None:
        super().__init__(samples_per_prompt)
        if system_prompt is not None:
            self._SYSTEM_PROMPT = system_prompt
        try:
            from vllm import LLM as VLLMEngine, SamplingParams
        except ImportError:
            raise ImportError("vLLM not installed. Run: pip install vllm")

        self._reasoning_effort = reasoning_effort
        self._no_thinking = no_thinking
        print(f"[VLLMLLMClass] Loading model: {model}  (this may take a minute…)")
        engine_args = {
            'model': model,
            'tensor_parallel_size': tensor_parallel_size,
            'dtype': dtype,
            'enforce_eager': enforce_eager,
            'max_model_len': max_model_len,
            'gpu_memory_utilization': gpu_memory_utilization,
            'trust_remote_code': True,
        }
        if expert_parallel:
            engine_args['enable_expert_parallel'] = True
        if kv_cache_dtype is not None:
            engine_args['kv_cache_dtype'] = kv_cache_dtype
        self._engine = VLLMEngine(**engine_args)
        self._tokenizer = self._engine.get_tokenizer()
        self._harmony = '<|channel|>' in self._tokenizer.get_vocab()
        self._dsv4 = _DSV4_ASSISTANT in self._tokenizer.get_vocab()
        if self._harmony:
            self._sampling_params = SamplingParams(
                temperature=temperature,
                max_tokens=max_tokens,
                n=samples_per_prompt,
            )
            if max_tokens < 4096:
                print(f'[VLLMLLMClass] WARNING: {model} reasons before it answers, and '
                      f'max_tokens={max_tokens} will likely cut that reasoning off. '
                      'Use --max-tokens 8192.')
        else:
            self._sampling_params = SamplingParams(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=1.0 if self._dsv4 else repetition_penalty,
                max_tokens=max_tokens,
                n=samples_per_prompt,   # generate all samples in one forward pass
            )
            if self._dsv4 and max_tokens < 4096:
                print(f'[VLLMLLMClass] WARNING: {model} reasons before it answers, and '
                      f'max_tokens={max_tokens} will likely cut that reasoning off. '
                      'Use --max-tokens 8192.')

    def draw_samples(self, prompt: str) -> Collection[str]:
        """Batch all n samples in a single forward pass."""
        messages = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ]
        # apply_chat_template handles different model families automatically
        if self._dsv4:
            text = _dsv4_prompt(self._SYSTEM_PROMPT, prompt, False)
            token_ids = self._tokenizer(text, add_special_tokens=False).input_ids
            prompts = [{'prompt_token_ids': token_ids}]
        else:
            template_kwargs = dict(tokenize=False, add_generation_prompt=True)
            if self._no_thinking:
                template_kwargs['enable_thinking'] = False
            if self._reasoning_effort is not None:
                template_kwargs["reasoning_effort"] = self._reasoning_effort
            try:
                full_prompt = self._tokenizer.apply_chat_template(messages, **template_kwargs)
            except Exception:
                # fallback for models without a registered chat template
                print('[VLLMLLMClass] WARNING: no chat template registered for this '
                      'model; falling back to plain concatenation')
                full_prompt = f"{self._SYSTEM_PROMPT}\n\n{messages[-1]['content']}"
            prompts = [full_prompt]
        outputs = self._engine.generate(prompts, self._sampling_params)
        if self._dsv4:
            answers = []
            for o in outputs[0].outputs:
                final = _dsv4_final(o.text)
                print(f'  [vllm] {len(o.token_ids)} tokens (finish={o.finish_reason})')
                print(f'\n{"-"*60}\n[LLM RAW RESPONSE]\n{"-"*60}\n{final}\n{"-"*60}\n[END RAW]\n{"-"*60}')
                answers.append(final)
            return answers
        if not self._harmony:
            answers = []
            for o in outputs[0].outputs:
                full = full_prompt + o.text
                if full.rfind('<think>') > full.rfind('</think>'):
                    print(f'  [vllm] reasoning not closed after {len(o.token_ids)} tokens '
                          f'(finish={o.finish_reason}); raise --max-tokens if this repeats')
                    answers.append('')
                    continue
                print(f'  [vllm] {len(o.token_ids)} tokens (finish={o.finish_reason})')
                answers.append(o.text)
            return answers
        answers = []
        for o in outputs[0].outputs:
            final = _harmony_final(self._tokenizer, o.token_ids)
            if final is None:
                print(f'  [vllm] no final answer after {len(o.token_ids)} tokens '
                      f'(finish={o.finish_reason}); raise --max-tokens if this repeats')
                answers.append('')
                continue
            print(f'  [vllm] {len(o.token_ids)} tokens (finish={o.finish_reason})')
            print(f'\n{"-"*60}\n[LLM RAW RESPONSE]\n{"-"*60}\n{final}\n{"-"*60}\n[END RAW]\n{"-"*60}')
            answers.append(final)
        return answers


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
            save_dir = os.environ.get('CORDEL_SAVE_DIR', 'nof_results')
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
                code = _clean_llm_output(raw)
                if not code.strip():
                    print(f'  [sampler] SKIP: LLM returned empty response')
                    continue

                self._sample_count += 1
                chosen = np.random.choice(self._evaluators)
                chosen.analyse(code, prompt.island_id, prompt.version_generated)

                # Re-check after each individual sample.
                if self._max_samples is not None and self._sample_count >= self._max_samples:
                    return
                if target_score is not None and self._database.best_score >= target_score:
                    print(f'\nTarget score {target_score:+.6f} reached '
                          f'(best={self._database.best_score:+.6f}). Stopping.')
                    return
