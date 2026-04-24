"""
OpenAI-compatible LLM helpers for providers whose model IDs are not in LlamaIndex's built-in OpenAI table.
"""

from __future__ import annotations

import os
from typing import Any

from llama_index.core.base.llms.types import LLMMetadata, MessageRole
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.llms.openai import OpenAI
from llama_index.llms.openai.utils import openai_modelname_to_contextsize


class OpenAICompatLLM(OpenAI):
    """
    Subclass of LlamaIndex ``OpenAI`` that supplies ``LLMMetadata`` without resolving the model
    against OpenAI's static registry (required for DeepSeek, DashScope Qwen, vLLM custom IDs, etc.).
    """

    _compat_context_window: int = PrivateAttr(default=65536)

    def __init__(self, *args: Any, compat_context_window: int | None = None, **kwargs: Any) -> None:
        """
        Args:
            *args: Positional args forwarded to ``OpenAI``.
            compat_context_window: Context length hint for token budgeting; defaults from ``LLM_CONTEXT_WINDOW`` env or 65536.
            **kwargs: Keyword args forwarded to ``OpenAI``.
        """
        super().__init__(*args, **kwargs)
        cw = compat_context_window
        if cw is None:
            cw = int(os.environ.get("LLM_CONTEXT_WINDOW", "65536"))
        self._compat_context_window = cw

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=self._compat_context_window,
            num_output=self.max_tokens or -1,
            is_chat_model=True,
            is_function_calling_model=True,
            model_name=self.model,
            system_role=MessageRole.SYSTEM,
        )


def build_llama_openai_llm(
    *,
    model: str,
    api_key: str,
    api_base: str | None,
    temperature: float = 0.0,
    compat_context_window: int | None = None,
) -> OpenAI:
    """
    Construct a LlamaIndex OpenAI-compatible LLM, using ``OpenAICompatLLM`` when the model id is unknown to OpenAI's registry.

    Args:
        model: Provider model name (e.g. ``deepseek-chat``, ``qwen-turbo``).
        api_key: API key for the endpoint.
        api_base: Base URL (e.g. ``https://api.deepseek.com``).
        temperature: Sampling temperature.
        compat_context_window: Optional override for non-OpenAI models' context window metadata.

    Returns:
        Configured ``OpenAI`` or ``OpenAICompatLLM`` instance.
    """
    common: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "api_key": api_key or "dummy",
        "api_base": api_base,
    }
    try:
        openai_modelname_to_contextsize(model)
    except ValueError:
        return OpenAICompatLLM(compat_context_window=compat_context_window, **common)
    return OpenAI(**common)
