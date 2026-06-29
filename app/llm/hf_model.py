"""
hf_model.py
-----------
Hugging Face text-generation LLM wrapper using the Serverless Inference API.

Responsibilities:
    - Connect to any LLM on Hugging Face using the online serverless Inference API.
    - Generate text given a prompt string using chat_completion (conversational models)
      with a fallback to text_generation.
    - Expose a clean :meth:`generate` method for the RAG pipeline.
    - Implement singleton pattern so the API client is configured once.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

from huggingface_hub import InferenceClient

from app.config.settings import settings
from app.utils.logger import get_logger

log = get_logger("llm")

# ---------------------------------------------------------------------------
# Thread-safe singleton state
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_instance: Optional["HFModel"] = None


class HFModel:
    """
    Model-agnostic Hugging Face online Inference API wrapper.

    Use :func:`get_llm` to obtain the shared singleton.

    Attributes:
        model_name: The Hugging Face model ID.
        device:     The resolved compute device (ignored in online mode, kept for compatibility).
    """

    def __init__(self, model_name: str, device: str) -> None:
        self.model_name = model_name
        self.device = device

        log.info("Initializing online Hugging Face InferenceClient for [bold]%s[/] ...", model_name)
        t0 = time.perf_counter()

        self._client = InferenceClient(
            model=model_name,
            token=settings.hf_token or None,
        )

        elapsed = time.perf_counter() - t0
        log.info("LLM client initialized in [green]%.2f s[/]", elapsed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        do_sample: bool = True,
        repetition_penalty: float = 1.1,
    ) -> tuple[str, float]:
        """
        Generate a response from the online LLM given a formatted prompt.

        Args:
            prompt:            The fully-formatted prompt string (including
                               system instructions and retrieved context).
            max_new_tokens:    Maximum tokens to generate.  Falls back to
                               ``settings.max_new_tokens``.
            temperature:       Sampling temperature.  Falls back to
                               ``settings.temperature``.
            do_sample:         Use sampling (True) or greedy decoding (False).
            repetition_penalty: Penalise token repetition to avoid loops.

        Returns:
            A tuple of:
            - ``str``:   The generated response text.
            - ``float``: Generation wall-clock time in **seconds**.

        Raises:
            RuntimeError: If the Inference API fails to produce any output.
        """
        max_tok = max_new_tokens if max_new_tokens is not None else settings.max_new_tokens
        temp = temperature if temperature is not None else settings.temperature

        log.debug(
            "Generating response online (max_new_tokens=%d, temp=%.2f) ...", max_tok, temp
        )
        t0 = time.perf_counter()

        response_text = ""
        # Try chat_completion first as it is standard and supported by conversational models
        try:
            response = self._client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tok,
                temperature=temp if (do_sample and temp > 0) else None,
            )
            if response and response.choices and response.choices[0].message.content is not None:
                response_text = response.choices[0].message.content
            else:
                raise ValueError("Empty response from chat_completion.")
        except Exception as exc:
            log.warning("chat_completion failed or not supported, falling back to text_generation: %s", exc)
            # Fallback to standard text generation
            response_text = self._client.text_generation(
                prompt,
                max_new_tokens=max_tok,
                temperature=temp if (do_sample and temp > 0) else None,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample and temp > 0,
            )

        elapsed = time.perf_counter() - t0
        log.info("LLM generation completed in [green]%.2f s[/]", elapsed)

        if not response_text:
            raise RuntimeError("LLM Inference API returned no output.")

        response = response_text.strip()
        return response, elapsed


# ---------------------------------------------------------------------------
# Factory / singleton accessor
# ---------------------------------------------------------------------------


def get_llm() -> HFModel:
    """
    Return the process-wide :class:`HFModel` singleton.

    The model client is initialized on the first call only. Thread-safe via
    double-checked locking.

    Returns:
        The shared :class:`HFModel` instance.
    """
    global _instance

    if _instance is not None:
        return _instance

    with _lock:
        if _instance is None:
            _instance = HFModel(
                model_name=settings.hf_model,
                device=settings.device,
            )
    return _instance
