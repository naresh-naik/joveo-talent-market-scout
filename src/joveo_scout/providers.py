"""Try configured chat providers without storing clients or credentials in graph state."""
from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from .config import Settings, get_settings

NAMES = {"gemini": "Gemini", "openai": "OpenAI", "grok": "Grok"}
T = TypeVar("T")
Schema = TypeVar("Schema", bound=BaseModel)


class ProvidersUnavailable(RuntimeError):
    """No configured provider returned a valid response for this operation."""


def provider_order(settings: Settings, preferred: str | None = None) -> list[str]:
    candidates = dict.fromkeys((settings.ai_provider, *NAMES))
    configured = [
        name for name in candidates
        if name in NAMES and (getattr(settings, f"{name}_api_key") or "").strip()
    ]
    if preferred in configured:
        start = configured.index(preferred)
        return configured[start:] + configured[:start]
    return configured


def create_model(settings: Settings, provider: str) -> BaseChatModel:
    options = dict(model=getattr(settings, f"{provider}_model"), timeout=60, max_retries=0)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(google_api_key=settings.gemini_api_key, **options)
    if provider == "grok":
        from langchain_xai import ChatXAI

        return ChatXAI(xai_api_key=settings.grok_api_key, temperature=0, **options)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(api_key=settings.openai_api_key, temperature=0, **options)


def call_model(
    preferred: str | None,
    operation: Callable[[BaseChatModel, str], T],
) -> tuple[T, str, str | None]:
    """Retry just the model operation. Search tools and graph interrupts run separately."""
    settings = get_settings()
    order = provider_order(settings, preferred)
    for index, name in enumerate(order):
        try:
            value = operation(create_model(settings, name), name)
        except Exception:
            # SDK exceptions can contain credentials, request content and provider URLs.
            continue
        notice = None
        if index:
            failed = ", ".join(NAMES[p] for p in order[:index])
            notice = f"{failed} could not complete this step. Continued with {NAMES[name]}."
        return value, name, notice
    raise ProvidersUnavailable("No configured model returned a usable response.")


def structured_call(
    preferred: str | None,
    schema: type[Schema],
    messages: list[BaseMessage],
    validate: Callable[[Schema], None] | None = None,
) -> tuple[Schema, str, str | None]:
    def invoke(model: BaseChatModel, _name: str) -> Schema:
        raw = model.with_structured_output(schema).invoke(messages)
        result = schema.model_validate(raw)
        if validate:
            validate(result)
        return result

    return call_model(preferred, invoke)
