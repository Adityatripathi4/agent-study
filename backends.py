"""Model access. One `generate(messages)` call, token counts included.

transformers only -- no vLLM. Recent vLLM builds dropped V100 support, and
Elwetritsch's GPU partition is V100.
"""
import time
import config


def pick_device(torch) -> str:
    """cuda > mps (Apple Silicon) > cpu."""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(repo: str, device: str) -> str:
    """fp16 on a GPU, fp32 on CPU or where the model is known to need it.

    Gemma 3 emits empty text in fp16. Some ops on Apple's MPS backend are
    also flaky in fp16 -- if local output comes back empty or garbled, pass
    --dtype float32; a 1.5B model in fp32 is ~6GB, which fits comfortably.
    """
    if any(s in repo.lower() for s in config.FORCE_FP32_SUBSTRINGS):
        return "float32"
    if device == "cpu":
        return "float32"
    return "float16"


class HFBackend:
    """Hugging Face transformers, greedy or sampled, chat-template aware."""

    def __init__(self, repo: str = None, device: str = None, dtype: str = None):
        import torch                                    # lazy: keeps --mock torch-free
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.repo = repo or config.MODEL_REPO

        self.device = device or pick_device(torch)
        self.dtype = dtype or pick_dtype(self.repo, self.device)
        device, dtype = self.device, self.dtype

        print(f"[model] {self.repo} on {device} ({dtype})")
        self.tokenizer = AutoTokenizer.from_pretrained(self.repo)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.repo, torch_dtype=getattr(torch, dtype),
        ).to(device).eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def set_seed(self, seed: int) -> None:
        # covers cpu and mps; cuda needs its own call as well
        self.torch.manual_seed(seed)
        if self.device == "cuda":
            self.torch.cuda.manual_seed_all(seed)

    def set_task(self, task) -> None:       # no-op; MockBackend needs it
        pass

    @staticmethod
    def _fold_system(messages):
        """Gemma's template has no system role. Prepend it to the first user
        turn instead, so every setup's prompt survives unchanged in content."""
        sys_parts = [m["content"] for m in messages if m["role"] == "system"]
        rest = [m for m in messages if m["role"] != "system"]
        if not sys_parts or not rest:
            return rest or messages
        head = dict(rest[0])
        head["content"] = "\n\n".join(sys_parts) + "\n\n" + head["content"]
        return [head] + rest[1:]

    def _apply_template(self, messages):
        """Templates differ in what they accept. Try, then degrade."""
        for msgs, kw in (
            # Qwen3 thinks by default, burning the whole budget on a
            # scratchpad; templates that don't know the flag raise TypeError.
            (messages, {"enable_thinking": False}),
            (messages, {}),
            (self._fold_system(messages), {"enable_thinking": False}),
            (self._fold_system(messages), {}),
        ):
            try:
                return self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, **kw)
            except Exception:                        # noqa: BLE001
                continue
        raise RuntimeError(
            f"no chat template worked for {self.repo}; roles="
            f"{[m['role'] for m in messages]}")

    def generate(self, messages, max_new_tokens: int = None) -> dict:
        max_new_tokens = max_new_tokens or config.MAX_NEW_TOKENS
        prompt = self._apply_template(messages)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        n_prompt = int(enc["input_ids"].shape[-1])

        t0 = time.perf_counter()
        with self.torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=config.TEMPERATURE > 0,
                temperature=config.TEMPERATURE,
                top_p=config.TOP_P,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed = time.perf_counter() - t0

        new_ids = out[0][n_prompt:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return {"text": text, "prompt_tokens": n_prompt,
                "completion_tokens": int(new_ids.shape[-1]),
                "seconds": elapsed}


class MockBackend:
    """TEST ONLY. Fakes a model so the pipeline can be proven without a GPU.

    Returns MBPP's reference solution for most tasks and something broken
    every `fail_every`-th task, so the plumbing produces a realistic mix of
    passes, failures and crashes.
    """

    BROKEN = ["```python\ndef wrong_name(x):\n    return x\n```",
              "Here you go!\n```python\ndef f(:\n```",
              "I am not sure how to do this."]

    def __init__(self, fail_every: int = 3):
        self.fail_every = fail_every
        self.task = None
        self.n = 0
        self.device, self.dtype, self.repo = "cpu", "mock", "mock://canned"

    def set_seed(self, seed: int) -> None:
        self.seed = seed

    def set_task(self, task) -> None:
        self.task = task

    @staticmethod
    def _fold_system(messages):
        """Gemma's template has no system role. Prepend it to the first user
        turn instead, so every setup's prompt survives unchanged in content."""
        sys_parts = [m["content"] for m in messages if m["role"] == "system"]
        rest = [m for m in messages if m["role"] != "system"]
        if not sys_parts or not rest:
            return rest or messages
        head = dict(rest[0])
        head["content"] = "\n\n".join(sys_parts) + "\n\n" + head["content"]
        return [head] + rest[1:]

    def _apply_template(self, messages):
        """Templates differ in what they accept. Try, then degrade."""
        for msgs, kw in (
            # Qwen3 thinks by default, burning the whole budget on a
            # scratchpad; templates that don't know the flag raise TypeError.
            (messages, {"enable_thinking": False}),
            (messages, {}),
            (self._fold_system(messages), {"enable_thinking": False}),
            (self._fold_system(messages), {}),
        ):
            try:
                return self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, **kw)
            except Exception:                        # noqa: BLE001
                continue
        raise RuntimeError(
            f"no chat template worked for {self.repo}; roles="
            f"{[m['role'] for m in messages]}")

    def generate(self, messages, max_new_tokens: int = None) -> dict:
        self.n += 1
        tid = int(self.task["task_id"]) if self.task else 0
        if tid % self.fail_every == 0:
            text = self.BROKEN[tid % len(self.BROKEN)]
        else:
            text = "Sure.\n```python\n" + self.task["code"] + "\n```"
        time.sleep(0.01)
        return {"text": text,
                "prompt_tokens": sum(len(m["content"]) for m in messages) // 4,
                "completion_tokens": len(text) // 4,
                "seconds": 0.01}


def make_backend(mock: bool = False, repo: str = None, device: str = None,
                 dtype: str = None):
    return (MockBackend() if mock
            else HFBackend(repo=repo, device=device, dtype=dtype))
