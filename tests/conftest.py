"""Keep offline tests independent of developer credentials."""

import pytest


@pytest.fixture(autouse=True)
def offline_settings(monkeypatch):
    monkeypatch.setattr("joveo_scout.config.load_dotenv", lambda: False)
    monkeypatch.setenv("AI_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-only")
    for name in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GEMINI_API_KEY", "GROK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
