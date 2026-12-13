"""Exercise the results screen offline with the saved assessment evidence."""

import json
from pathlib import Path

import pytest
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from joveo_scout.graph import render_markdown
from joveo_scout.schemas import MarketBrief


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("sample,country", [("clear_request", "in"), ("ambiguous_request", "us")])
def test_snapshot_preserves_full_brief_and_downloads(monkeypatch, sample, country):
    saved = json.loads((ROOT / "samples" / f"{sample}.json").read_text())
    brief = MarketBrief.model_validate(saved["brief"])
    sources = saved["postings"]
    markdown = render_markdown(brief, sources, country)
    downloads = {}
    original = DeltaGenerator.download_button

    def record_download(self, *args, **kwargs):
        downloads[kwargs["file_name"]] = kwargs["data"]
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DeltaGenerator, "download_button", record_download)
    monkeypatch.setattr("joveo_scout.graph.build_graph", lambda: None)
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"))
    app.session_state["result"] = {
        "brief": brief,
        "posting_sources": sources,
        "output_markdown": markdown,
    }
    app.run(timeout=30)
    assert not app.exception
    assert {"Recruiter snapshot", "Market brief", "Evidence postings"} <= {
        tab.label for tab in app.tabs
    }
    assert markdown.strip() in [block.value.strip() for block in app.markdown]
    assert downloads["talent-market-brief.md"] == markdown
    exported = json.loads(downloads["talent-market-brief.json"])
    assert exported == {"brief": brief.model_dump(mode="json"), "postings": sources}
    ids = {row["posting_id"] for row in sources}
    assert len(ids) == len(sources) == brief.postings_analysed
    for row in sources:
        assert row["posting_id"] in markdown
        assert row["source_url"] in markdown


@pytest.mark.parametrize("sample,country", [("clear_request", "in"), ("ambiguous_request", "us")])
def test_published_samples_match_transcript_and_evidence(sample, country):
    path = ROOT / "samples" / sample
    data = json.loads(path.with_suffix(".json").read_text())
    brief = MarketBrief.model_validate(data["brief"])
    assert path.with_suffix(".md").read_text().rstrip() == render_markdown(
        brief, data["postings"], country
    ).rstrip()
    assert brief.questions_asked == data["questions_asked"]
    assert brief.answers_received == list(data["answers_received"].values())
    assert len(brief.questions_asked) == len(brief.answers_received)
    assert bool(brief.questions_asked) == (sample == "ambiguous_request")
    ids = {p["posting_id"] for p in data["postings"]}
    assert ids and len(ids) == brief.postings_analysed
    for skill in brief.skill_evidence:
        assert set(skill.evidence) <= ids
        assert len(set(skill.evidence)) == skill.postings_mentioning
    for insight in brief.insights:
        assert set(insight.evidence) <= ids
        assert len(set(insight.evidence)) == insight.postings_behind
