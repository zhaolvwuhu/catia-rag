"""
Query transforms: JSON-only English rewrite for retrieval (Qwen / OpenAI-compatible).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional

from llama_index.core.indices.query.query_transform.base import BaseQueryTransform
from llama_index.core.llms import LLM
from llama_index.core.prompts.mixin import PromptDictType
from llama_index.core.schema import QueryBundle

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You rewrite user queries for CATIA / 3DEXPERIENCE / CAA / COM automation documentation search. "
    "Preserve correct English API names, framework names, and acronyms. "
    "Rules: output ONLY one JSON object — no markdown fences, no preamble like 'Here is', no trailing commentary. "
    'Schema: {"q_en": "<concise English search line>"}'
)


class QwenJsonEnQueryTransform(BaseQueryTransform):
    """
    Call an OpenAI-compatible LLM (e.g. Qwen-Turbo) to produce ``{"q_en": "..."}``.

    解析 **仅** 使用 ``json.loads``（及可选的 fenced code 剥离）；失败时保留原 ``query_str`` 并打日志，
    供调用方走 Dense/BM25 降级（**禁止**用正则从自然语言中抽取英文子串作为主查询）。
    """

    def __init__(self, llm: LLM) -> None:
        """
        Args:
            llm: LlamaIndex ``LLM`` configured for the provider (DashScope OpenAI-compatible, etc.).
        """
        self._llm = llm

    def _get_prompts(self) -> PromptDictType:
        return {}

    def _update_prompts(self, prompts: PromptDictType) -> None:
        return

    def _run(self, query_bundle: QueryBundle, metadata: Dict) -> QueryBundle:
        user_q = query_bundle.query_str.strip()
        prompt = f"{_SYSTEM_PROMPT}\nUser query:\n{user_q}\nJSON:"
        try:
            resp = self._llm.complete(prompt)
            raw = (resp.text or "").strip()
            raw = _strip_json_fence(raw)
            data = json.loads(_coerce_llm_json_object(raw))
            q_en = data.get("q_en")
            if not isinstance(q_en, str) or not q_en.strip():
                raise ValueError("missing q_en")
            q_en = q_en.strip()
            logger.info(
                "MVP-2 rewrite ok: q_en=%r (q_zh prefix=%r)",
                q_en,
                (user_q[:72] + "…") if len(user_q) > 72 else user_q,
            )
            return QueryBundle(query_str=q_en, custom_embedding_strs=[q_en])
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "MVP-2 rewrite fallback: %s — using original query for downstream (no regex extraction)",
                type(exc).__name__,
            )
            return query_bundle


def _strip_json_fence(text: str) -> str:
    """Remove optional ```json fences from model output."""
    text = text.strip()
    m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text


def _coerce_llm_json_object(text: str) -> str:
    """
    Best-effort extraction of a single JSON object from noisy LLM output (preamble / trailing text).

    Args:
        text: Raw model output, optionally after fence stripping.

    Returns:
        A substring that ``json.loads`` is more likely to accept.
    """
    text = text.strip()
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def build_qwen_llm(settings: Any) -> LLM:
    """
    Factory for OpenAI-compatible client (DeepSeek, Qwen via DashScope, vLLM, etc.).

    Args:
        settings: ``AppSettings`` with ``openai_api_*`` and ``qwen_query_model``.

    Returns:
        LlamaIndex OpenAI-compatible LLM instance.
    """
    from catia_rag.llm_openai_compat import build_llama_openai_llm

    return build_llama_openai_llm(
        model=settings.qwen_query_model,
        temperature=0.0,
        api_key=settings.openai_api_key or "dummy",
        api_base=settings.openai_api_base,
    )
