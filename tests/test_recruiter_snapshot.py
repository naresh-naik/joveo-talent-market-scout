import json
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from streamlit.testing.v1 import AppTest

from joveo_scout.schemas import MarketBrief, SkillEvidence
from joveo_scout.snapshot import _dashboard, _search_evidence

ROOT = Path(__file__).resolve().parents[1]


def sample():
    saved = json.loads((ROOT / "samples/clear_request.json").read_text())
    return MarketBrief.model_validate(saved["brief"]), saved["postings"]


def test_benchmark_requires_five_in_same_group():
    brief, rows = sample()
    rows = rows[:7]
    for i, row in enumerate(rows):
        row.update(salary_min=100, salary_max=200, salary_currency="INR" if i < 6 else "USD",
                   salary_period="month" if i < 4 or i == 6 else "year")
    result = {"posting_sources": rows}
    html = _dashboard(brief, result)
    assert "No reliable range" in html
    assert "Median 150" not in html
    rows[4]["salary_period"] = "month"
    html = _dashboard(brief, result)
    assert "INR per month · 5 postings" in html
    assert "Median 150" in html
    assert "USD per month" not in html and "INR per year" not in html


def test_snapshot_uses_analyzed_skill_denominator_and_escapes_labels():
    brief, rows = sample()
    brief.skills_analyzed_postings = 10
    brief.skill_evidence = [SkillEvidence(skill="<SQL>", postings_mentioning=4,
                                          postings_in_skill_analysis=10, share_percent=40)]
    html = _dashboard(brief, {"posting_sources": rows})
    assert "4 of 10 analyzed postings mention &lt;SQL&gt;" in html
    assert "<SQL>" not in html
    assert "Competitive" not in html
    assert "Low confidence" in html


def test_no_results_has_no_title_or_pay_recommendation():
    brief, _ = sample()
    brief.postings_analysed = 0
    brief.recency_counts = {}
    brief.employer_counts = []
    html = _dashboard(brief, {})
    assert "Broaden the search" in html
    assert "No reliable range" in html
    assert "Revisit the search" in html


def test_recorded_calls_and_exclusions():
    call = AIMessage(content="", tool_calls=[{
        "name": "search_adzuna_jobs", "id": "1",
        "args": {"query": "Analyst", "location": "Austin", "country_code": "us"},
    }])
    row = {"posting_id": "abc", "title": "Accountant"}
    response = ToolMessage(content=json.dumps({"results": [row]}), tool_call_id="1")
    calls, excluded = _search_evidence({"messages": [call, response], "irrelevant_posting_ids": ["abc"]})
    assert calls == [{"Query": "Analyst", "Location": "Austin", "Country": "us", "Days": 30, "Page": 1}]
    assert excluded == [row]


def test_title_selection_is_local_to_recruiter_snapshot():
    brief, rows = sample()
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"))
    app.session_state["result"] = {"brief": brief, "posting_sources": rows,
                                   "output_markdown": "Unchanged full report"}
    app.run(timeout=30)
    assert not app.exception
    app.multiselect[0].select("Data Analyst").run(timeout=30)
    assert not app.exception
    snapshot, report, evidence = app.tabs[:3]
    assert len(snapshot.dataframe[0].value) == sum(r["title"] == "Data Analyst" for r in rows)
    assert "Unchanged full report" in [item.value for item in report.markdown]
    assert list(evidence.dataframe[0].value["Posting ID"]) == [row["posting_id"] for row in rows]
