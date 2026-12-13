from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_credential_free_demo_shows_both_saved_reports(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "streamlit_app.py")).run(timeout=30)
    for index, sample in enumerate(("clear_request", "ambiguous_request")):
        if index:
            app.radio[0].set_value(app.radio[0].options[index]).run(timeout=30)
        assert not app.exception
        assert len(app.tabs) == 3
        report = Path(__file__).parents[1] / "samples" / f"{sample}.md"
        assert report.read_text().strip() in [x.value.strip() for x in app.tabs[1].markdown]
        assert len(app.tabs[2].dataframe[0].value) == 40
        assert len(app.get("download_button")) == 2
