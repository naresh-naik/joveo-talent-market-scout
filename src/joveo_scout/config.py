from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    ai_provider: str
    openai_api_key: str | None
    openai_model: str
    gemini_api_key: str | None
    gemini_model: str
    grok_api_key: str | None
    grok_model: str
    adzuna_app_id: str | None
    adzuna_app_key: str | None
    adzuna_country: str


def get_settings() -> Settings:
    load_dotenv()
    provider = os.getenv("AI_PROVIDER", "gemini").strip().lower()
    if provider not in {"openai", "gemini", "grok"}:
        provider = "gemini"
    return Settings(
        ai_provider=provider,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        grok_api_key=os.getenv("GROK_API_KEY"),
        grok_model=os.getenv("GROK_MODEL", "grok-3-mini"),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID"),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY"),
        adzuna_country=os.getenv("ADZUNA_COUNTRY", "in").lower(),
    )
