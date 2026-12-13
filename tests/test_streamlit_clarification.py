from pathlib import Path
from types import SimpleNamespace

from langgraph.types import Command
import streamlit as st
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).parents[1] / "streamlit_app.py"


def test_ambiguous_intake_pauses_and_resumes_from_ui(monkeypatch):
    class FakeGraph:
        def __init__(self):
            self.paused = False
            self.resume_values = None
            self.resume_config = None
            self.initial_config = None

        def stream(self, input_value, config, stream_mode):
            if isinstance(input_value, Command):
                self.resume_values = input_value.resume
                self.resume_config = config
                self.paused = False
                yield {"apply_clarification": {}}
            else:
                self.initial_config = config
                self.paused = True
                yield {"assess_request": {}}

        def get_state(self, config):
            interrupts = []
            if self.paused:
                interrupts = [SimpleNamespace(value={
                    "kind": "clarification",
                    "questions": [
                        "What kind of engineer do you mean (for example, software, civil, or mechanical)?",
                        "Should I treat Texas as the full region or a specific city?",
                    ],
                })]
            return SimpleNamespace(
                values={"brief": None, "warnings": [], "error": None},
                tasks=[SimpleNamespace(interrupts=interrupts)],
            )

    fake_graph = FakeGraph()
    monkeypatch.setenv("ADZUNA_APP_ID", "offline-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "offline-key")
    monkeypatch.setattr("joveo_scout.graph.build_graph", lambda: fake_graph)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    next(item for item in app.text_input if item.label == "Role").set_value("Engineer")
    next(item for item in app.text_input if item.label == "Location").set_value("Texas")

    next(button for button in app.button if button.label == "Start market research").click().run(timeout=30)

    assert not app.exception
    assert [item.label for item in app.text_input if item.label.startswith(("What kind", "Should I treat"))] == [
        "What kind of engineer do you mean (for example, software, civil, or mechanical)?",
        "Should I treat Texas as the full region or a specific city?",
    ]
    assert len([button for button in app.button if button.label == "Resume research"]) == 1

    questions = [item for item in app.text_input if item.label.startswith(("What kind", "Should I treat"))]
    questions[0].set_value("Software Engineer")
    questions[1].set_value("Austin")
    next(button for button in app.button if button.label == "Resume research").click().run(timeout=30)

    assert not app.exception
    assert fake_graph.resume_values == {"role": "Software Engineer", "location": "Austin"}
    assert fake_graph.initial_config == fake_graph.resume_config
    assert not any(item.label.startswith(("What kind", "Should I treat")) for item in app.text_input)


def test_search_plan_approval_pause_and_edit_flow_in_ui(monkeypatch):
    class FakeGraph:
        def __init__(self):
            self.paused = False
            self.initial_config = None
            self.resume_config = None
            self.resume_values = None
            self.fetch_started = False

        def stream(self, input_value, config, stream_mode):
            if isinstance(input_value, Command):
                self.resume_values = input_value.resume
                self.resume_config = config
                self.fetch_started = True
                self.paused = False
                yield {"search_agent": {}}
            else:
                self.initial_config = config
                self.paused = True
                yield {"plan_search": {}}

        def get_state(self, config):
            interrupts = []
            if self.paused:
                interrupts = [SimpleNamespace(value={
                    "kind": "search_plan_approval",
                    "search_plan": {
                        "title_variants": ["Data Analyst", "Business Analyst"],
                        "location_query": "Bangalore",
                        "country_code": "in",
                        "posted_within_days": 30,
                        "rationale": "Role and location based search plan.",
                    },
                })]
            return SimpleNamespace(
                values={"brief": None, "warnings": [], "error": None},
                tasks=[SimpleNamespace(interrupts=interrupts)],
            )

    fake_graph = FakeGraph()
    monkeypatch.setenv("ADZUNA_APP_ID", "offline-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "offline-key")
    monkeypatch.setattr("joveo_scout.graph.build_graph", lambda: fake_graph)
    st.cache_resource.clear()
    app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    next(button for button in app.button if button.label == "Start market research").click().run(timeout=30)

    assert not app.exception
    assert "Review search plan" in [heading.value for heading in app.subheader]
    assert not fake_graph.fetch_started
    next(item for item in app.text_input if item.label == "Job title variants (comma-separated)").set_value("Data Analyst, BI Analyst")
    next(item for item in app.text_input if item.label == "Search location").set_value("Pune")
    next(item for item in app.text_input if item.label == "Country code").set_value("in")
    [item for item in app.number_input if item.label == "Posted within (days)"][-1].set_value(14)
    next(button for button in app.button if button.label == "Approve plan and fetch postings").click().run(timeout=30)

    assert not app.exception
    assert fake_graph.fetch_started
    assert fake_graph.initial_config == fake_graph.resume_config
    assert fake_graph.resume_values == {
        "title_variants": ["Data Analyst", "BI Analyst"],
        "location_query": "Pune",
        "country_code": "in",
        "posted_within_days": 14,
        "rationale": "Role and location based search plan.",
    }
