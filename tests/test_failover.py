"""Exercise real graph routing and checkpoints with offline providers and job data."""
import json
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from joveo_scout import providers
from joveo_scout.config import get_settings
from joveo_scout.graph import (
    analyse_skill_batch, build_graph, plan_search, search_agent, write_brief,
)
from joveo_scout.schemas import HiringRequest, SearchPlan

REQUEST = HiringRequest(role="Data Analyst", location="Bangalore", target_postings=1)
PLAN = SearchPlan(title_variants=["Data Analyst"], location_query="Bangalore",
                  country_code="in", posted_within_days=14, rationale="Exact title")
ARGS = dict(query="Data Analyst", location="Bangalore", country_code="in", max_days_old=14)


@pytest.fixture
def models(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "offline")
    monkeypatch.setenv("GROK_API_KEY", "offline")
    clients = {}
    for name in providers.NAMES:
        client = Mock()
        client.with_structured_output.return_value = client
        client.bind_tools.return_value = client
        clients[name] = client
    monkeypatch.setattr(providers, "create_model", lambda settings, name: clients[name])
    return clients


def test_provider_order_skips_missing_keys_and_respects_preferences(monkeypatch, models):
    assert providers.provider_order(get_settings()) == ["gemini", "openai", "grok"]
    assert providers.provider_order(get_settings(), "openai") == ["openai", "grok", "gemini"]
    monkeypatch.setenv("AI_PROVIDER", "grok")
    monkeypatch.setenv("GEMINI_API_KEY", "  ")
    assert providers.provider_order(get_settings()) == ["grok", "openai"]
    monkeypatch.delenv("GROK_API_KEY")
    assert providers.provider_order(get_settings()) == ["openai"]


def test_plan_tries_third_provider_without_leaking_errors(models):
    models["gemini"].invoke.side_effect = TimeoutError("sensitive details")
    models["openai"].invoke.side_effect = RuntimeError("429 quota exceeded")
    models["grok"].invoke.return_value = PLAN
    result = plan_search({"request": REQUEST})
    assert result["active_provider"] == "grok"
    assert result["search_plan"] == PLAN
    assert "Grok" in result["warnings"][0]
    assert "sensitive details" not in str(result)
    assert all(client.invoke.call_count == 1 for client in models.values())


def test_invalid_skill_batch_is_retried_on_backup(models):
    models["gemini"].invoke.return_value = {"postings": []}
    models["openai"].invoke.return_value = {"postings": [{"posting_id": "1", "skills": ["SQL"]}]}
    batch = analyse_skill_batch({"skill_batch": [{"posting_id": "1"}], "batch_index": 0})
    result = batch["skill_batch_results"][0]
    assert result["provider"] == "openai"
    assert result["rows"] == [{"posting_id": "1", "skills": ["SQL"]}]
    models["grok"].invoke.assert_not_called()


def test_brief_retries_schema_failure_and_keeps_guardrails(models):
    models["gemini"].invoke.return_value = {}
    models["openai"].invoke.return_value = {
        "summary": "No listings were found. Try another search.",
        "insights": [], "recommended_title": "Data Analyst",
        "salary_band": "Invented", "salary_basis": "None", "top_skills": [],
        "hiring_outlook": "Favourable", "hiring_outlook_reason": "Test assessment.",
        "postings_analysed": 500,
    }
    result = write_brief({"request": REQUEST})
    assert result["active_provider"] == "openai"
    assert result["brief"].postings_analysed == 0
    assert "Insufficient" in result["brief"].salary_band
    models["grok"].invoke.assert_not_called()


def test_recovery_after_tool_call_preserves_history_and_rejects_duplicate(models):
    prior = AIMessage(content="", tool_calls=[
        {"id": "a", "name": "search_adzuna_jobs", "args": ARGS}
    ])
    evidence = ToolMessage(content=json.dumps({"results": [{"title": "private text"}]}),
                           tool_call_id="a")
    models["gemini"].invoke.side_effect = TimeoutError()
    models["openai"].invoke.return_value = prior
    models["grok"].invoke.return_value = AIMessage(content="Finished.")
    result = search_agent({"request": REQUEST, "search_plan": PLAN,
                           "messages": [prior, evidence], "active_provider": "gemini",
                           "search_tool_calls": 1})
    assert result["active_provider"] == "grok"
    assert result["search_tool_calls"] == 1
    assert not result["messages"][-1].tool_calls
    assert "private text" not in str(models["grok"].invoke.call_args)
    assert "Data Analyst" in str(models["grok"].invoke.call_args)


def test_total_outage_resumes_once_and_keeps_approved_query(monkeypatch, models):
    for client in models.values():
        client.invoke.side_effect = ConnectionError("sensitive details")
    monkeypatch.setenv("ADZUNA_APP_ID", "offline-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "offline-key")
    response = Mock(status_code=200)
    response.json.return_value = {"results": [{
        "id": 7, "title": "Data Analyst", "location": {"display_name": "Pune"},
        "redirect_url": "https://www.adzuna.in/details/7",
    }]}
    fetch = Mock(return_value=response)
    monkeypatch.setattr("joveo_scout.jobs.httpx.get", fetch)
    graph = build_graph()
    config = {"configurable": {"thread_id": "outage"}}
    paused = graph.invoke({"request": REQUEST}, config)
    assert paused["__interrupt__"][0].value["kind"] == "search_plan_approval"
    fetch.assert_not_called()
    result = graph.invoke(Command(resume={"location_query": "Pune", "posted_within_days": 7}), config)
    fetch.assert_called_once()
    params = fetch.call_args.kwargs["params"]
    assert (params["where"], params["max_days_old"]) == ("Pune", 7)
    assert result["brief"].postings_analysed == 1
    assert result["posting_sources"][0]["posting_id"] == "7"
    assert result["search_tool_calls"] == 1
    assert result["search_degraded"]
    assert "sensitive details" not in str(result["warnings"])
    assert "7" in result["output_markdown"]


def test_recovered_provider_survives_plan_approval_and_tool_execution(monkeypatch, models):
    models["gemini"].invoke.side_effect = TimeoutError()
    models["openai"].invoke.side_effect = [
        PLAN,
        AIMessage(content="", tool_calls=[
            {"id": "first", "name": "search_adzuna_jobs", "args": ARGS}
        ]),
        AIMessage(content="Search finished."),
        {"postings": [{"posting_id": "7", "skills": ["SQL"]}]},
        {
            "summary": "A single posting mentions SQL. Evidence is limited.",
            "insights": [], "recommended_title": "Data Analyst",
            "salary_band": "Unknown", "salary_basis": "None", "top_skills": ["SQL"],
            "hiring_outlook": "Competitive", "hiring_outlook_reason": "Limited evidence.",
            "postings_analysed": 1,
        },
    ]
    monkeypatch.setenv("ADZUNA_APP_ID", "offline-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "offline-key")
    response = Mock(status_code=200)
    response.json.return_value = {"results": [{
        "id": 7, "title": "Data Analyst", "description": "SQL",
        "redirect_url": "https://www.adzuna.in/details/7",
    }]}
    fetch = Mock(return_value=response)
    monkeypatch.setattr("joveo_scout.jobs.httpx.get", fetch)
    graph = build_graph()
    config = {"configurable": {"thread_id": "recovered"}}
    paused = graph.invoke({"request": REQUEST}, config)
    assert paused["active_provider"] == "openai"
    result = graph.invoke(Command(resume=PLAN.model_dump()), config)
    assert result["active_provider"] == "openai"
    assert result["brief"].skill_evidence[0].evidence == ["7"]
    assert result["brief"].summary.startswith("A single posting")
    assert "OpenAI" in result["warnings"][0]
    models["gemini"].invoke.assert_called_once()
    models["grok"].invoke.assert_not_called()
    fetch.assert_called_once()
