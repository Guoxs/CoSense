"""LLM model helpers for providers that reject ``response_format.type=json_schema``."""

from __future__ import annotations

import asyncio
from typing import Any

from openai import AsyncOpenAI, omit
from openai.types import ChatModel

from agents.agent_output import AgentOutputSchemaBase
from agents.models.chatcmpl_converter import Converter
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel


def model_uses_json_object_only(model_name: str) -> bool:
    """True when the provider only accepts ``json_object``, not ``json_schema``."""
    return "deepseek" in model_name.lower()


class _JsonObjectConverter(Converter):
    @classmethod
    def convert_response_format(
        cls, final_output_schema: AgentOutputSchemaBase | None
    ) -> dict[str, str] | Any:
        if not final_output_schema or final_output_schema.is_plain_text():
            return omit
        return {"type": "json_object"}


_converter_lock = asyncio.Lock()


class JsonObjectCompatChatCompletionsModel(OpenAIChatCompletionsModel):
    """Structured-output agent model that uses ``json_object`` for the API call."""

    async def _fetch_response(self, *args: Any, **kwargs: Any) -> Any:
        async with _converter_lock:
            original = Converter.convert_response_format
            Converter.convert_response_format = _JsonObjectConverter.convert_response_format
            try:
                return await super()._fetch_response(*args, **kwargs)
            finally:
                Converter.convert_response_format = original


def create_chat_completions_model(
    model: str | ChatModel,
    openai_client: AsyncOpenAI,
) -> OpenAIChatCompletionsModel:
    if model_uses_json_object_only(str(model)):
        return JsonObjectCompatChatCompletionsModel(model=model, openai_client=openai_client)
    return OpenAIChatCompletionsModel(model=model, openai_client=openai_client)
