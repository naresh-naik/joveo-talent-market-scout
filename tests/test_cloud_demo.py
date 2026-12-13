from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_credential_free_demo_shows_both_saved_reports(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "streamlit_app.py")).run(timeout=30)
    assert not app.exception
    assert app.radio[0].value == "New research"
    assert {"Role", "Location"} <= {field.label for field in app.text_input}
    assert next(b for b in app.button if b.label == "Start market research").disabled
    assert not app.tabs
    app.radio[0].set_value("Sample runs").run(timeout=30)
    for index, sample in enumerate(("clear_request", "ambiguous_request")):
        if index:
            app.radio[1].set_value(app.radio[1].options[index]).run(timeout=30)
        assert not app.exception
        assert len(app.tabs) == 3
        report = Path(__file__).parents[1] / "samples" / f"{sample}.md"
        assert report.read_text().strip() in [x.value.strip() for x in app.tabs[1].markdown]
        assert len(app.tabs[2].dataframe[0].value) == 40
        assert len(app.get("download_button")) == 2
    app.radio[0].set_value("New research").run(timeout=30)
    assert not app.tabs and not app.exception
    assert any(field.label == "Role" for field in app.text_input)


def test_live_homepage_also_offers_samples(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "offline-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "offline-key")
    app = AppTest.from_file(str(Path(__file__).parents[1] / "streamlit_app.py")).run(timeout=30)
    assert app.radio[0].value == "New research"
    assert not next(b for b in app.button if b.label == "Start market research").disabled
    app.radio[0].set_value("Sample runs").run(timeout=30)
    assert not app.exception and len(app.tabs) == 3


def test_backup_key_enables_research_when_primary_is_missing(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    monkeypatch.setenv("ADZUNA_APP_ID", "offline-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "offline-key")
    app = AppTest.from_file(str(Path(__file__).parents[1] / "streamlit_app.py")).run(timeout=30)
    assert not app.exception
    assert not next(b for b in app.button if b.label == "Start market research").disabled
    assert any("Primary provider: OpenAI" in x.value for x in app.sidebar.markdown)
