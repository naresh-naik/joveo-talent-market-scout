import json
from datetime import date

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import create_model
import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from joveo_scout.graph import (
    assess_request,
    approve_search_plan,
    analyse_market,
    _salary_coverage,
    _salary_band,
    _posting_recency,
    analyse_skill_batch,
    dispatch_skill_batches,
    finalize_market_analysis,
    collect_postings,
    _posting_matches_role,
    plan_search,
    write_brief,
    route_clarity,
    route_posting_count,
    route_after_clarification,
    clarify_request,
    apply_clarification,
)
from joveo_scout.schemas import HiringRequest, Insight, JobPosting, MarketBrief, PostingSkills, SearchPlan, SkillBatch
from joveo_scout.state import ScoutState


def test_vague_request_pauses_and_resumes_same_thread():
    builder = StateGraph(ScoutState)
    builder.add_node("assess", assess_request)
    builder.add_node("clarify", clarify_request)
    builder.add_node("apply", apply_clarification)
    builder.add_edge(START, "assess")
    builder.add_conditional_edges("assess", route_clarity, {"clarify": "clarify", "plan_search": END})
    builder.add_edge("clarify", "apply")
    builder.add_edge("apply", END)
    graph = builder.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "clarification-test"}}

    paused = graph.invoke(
        {"request": HiringRequest(role="Engineer", location="Texas")}, config=config
    )
    assert paused["__interrupt__"][0].value["questions"] == [
        "What kind of engineer do you mean (for example, software, civil, or mechanical)?",
        "Should I treat Texas as the full region or a specific city?",
    ]

    resumed = graph.invoke(
        Command(resume={"role": "Software Engineer", "location": "Austin", "country_code": "us"}),
        config=config,
    )
    assert resumed["request"].role == "Software Engineer"
    assert resumed["request"].location == "Austin"
    assert resumed["request"].country_code == "us"


def test_search_plan_pauses_for_edit_and_resumes_with_validated_plan():
    builder = StateGraph(ScoutState)
    builder.add_node("review", approve_search_plan)
    builder.add_edge(START, "review")
    builder.add_edge("review", END)
    graph = builder.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "plan-review-test"}}
    plan = SearchPlan(title_variants=["Data Analyst"], location_query="Bangalore",
                      country_code="in", posted_within_days=30, rationale="Initial plan")

    paused = graph.invoke({"search_plan": plan}, config=config)
    assert paused["__interrupt__"][0].value["kind"] == "search_plan_approval"
    resumed = graph.invoke(Command(resume={
        "title_variants": ["Business Intelligence Analyst"], "location_query": "Pune",
        "country_code": "in", "posted_within_days": 14, "rationale": "Edited by user",
    }), config=config)

    assert resumed["search_plan"].title_variants == ["Business Intelligence Analyst"]
    assert resumed["search_plan"].location_query == "Pune"
    assert resumed["search_plan"].posted_within_days == 14


def test_vague_clarification_answer_reasks_and_valid_answer_resumes():
    builder = StateGraph(ScoutState)
    builder.add_node("assess", assess_request)
    builder.add_node("clarify", clarify_request)
    builder.add_node("apply", apply_clarification)
    builder.add_edge(START, "assess")
    builder.add_conditional_edges("assess", route_clarity, {"clarify": "clarify", "plan_search": END})
    builder.add_edge("clarify", "apply")
    builder.add_conditional_edges("apply", route_after_clarification,
                                  {"clarify": "clarify", "plan_search": END, "stop": END})
    graph = builder.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "vague-answer-test"}}

    graph.invoke({"request": HiringRequest(role="Engineer", location="Texas")}, config=config)
    repeated = graph.invoke(Command(resume={"role": "Engineer", "location": "Texas"}), config=config)
    assert repeated["__interrupt__"][0].value["questions"]
    resumed = graph.invoke(Command(resume={"role": "Software Engineer", "location": "Austin"}), config=config)

    assert resumed["request"].role == "Software Engineer"
    assert resumed["request"].location == "Austin"
    assert resumed["asked_questions"] == repeated["__interrupt__"][0].value["questions"] * 2
    assert resumed["received_answers"] == ["Engineer", "Texas", "Software Engineer", "Austin"]
    assert route_after_clarification({"clarification_questions": []}) == "plan_search"


def test_repeated_vague_answers_stop_gracefully_after_three_rounds():
    result = apply_clarification({
        "request": HiringRequest(role="Engineer", location="Texas"),
        "clarification_answers": {"role": "Engineer", "location": "Texas"},
        "clarification_rounds": 2,
    })

    assert result["error"].startswith("The request is still too vague")
    assert route_after_clarification(result) == "stop"


def test_invalid_salary_bounds_are_cleared_and_warned():
    state = {
        "request": HiringRequest(role="Analyst", location="Pune"),
        "messages": [ToolMessage(content=json.dumps({"results": [
            {"posting_id": "inverted", "title": "Analyst", "location": "Pune", "salary_min": 200, "salary_max": 100},
            {"posting_id": "negative", "title": "Analyst", "location": "Pune", "salary_min": -10, "salary_max": 100},
        ]}), tool_call_id="salary-call")],
    }

    result = collect_postings(state)

    assert len(result["postings"]) == 2
    assert all(p.salary_min is None and p.salary_max is None for p in result["postings"])
    assert len([warning for warning in result["warnings"] if "Invalid salary bounds" in warning]) == 2


@pytest.mark.parametrize(
    ("role", "location", "expected_questions"),
    [
        ("Data Analyst", "Bangalore", []),
        ("Scientist", "Pune", ["What kind of scientist do you mean (for example, data, laboratory, or research)?"]),
        ("Data Analyst", "India", ["Should I treat India as the full region or a specific city?"]),
        ("", "", ["What job role or discipline are you hiring for?", "Which city, region, or country should I search?"]),
    ],
)
def test_clarity_routing_for_clear_and_ambiguous_requests(role, location, expected_questions):
    state = assess_request({"request": HiringRequest(role=role, location=location)})

    assert state["clarification_questions"] == expected_questions
    assert route_clarity(state) == ("clarify" if expected_questions else "plan_search")


def test_collector_deduplicates_and_skips_malformed_rows():
    valid = {
        "posting_id": "123",
        "title": "Data Analyst",
        "company": "Example Co",
        "location": "Bangalore",
        "source_url": "https://www.adzuna.in/jobs/123",
    }
    state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore"),
        "messages": [
            ToolMessage(
                content=json.dumps({"results": [valid, valid, {"posting_id": "bad"}]}),
                tool_call_id="search-call",
            )
        ]
    }

    result = collect_postings(state)

    assert [posting.posting_id for posting in result["postings"]] == ["123"]
    assert any("malformed job listing" in warning for warning in result["warnings"])


def test_job_posting_with_source_url_roundtrips_through_checkpoint_serializer():
    allowed_types = [
        ("joveo_scout.schemas", name)
        for name in ("HiringRequest", "SearchPlan", "JobPosting", "MarketBrief", "Insight", "SkillBatch", "PostingSkills")
    ]
    serializer = JsonPlusSerializer(allowed_msgpack_modules=allowed_types)
    posting = JobPosting(
        posting_id="123", title="Data Analyst", location="Bangalore",
        source_url="https://www.adzuna.in/jobs/123",
    )

    encoded = serializer.dumps_typed({"postings": [posting]})
    restored = serializer.loads_typed(encoded)

    assert restored["postings"][0] == posting
    assert str(restored["postings"][0].source_url) == "https://www.adzuna.in/jobs/123"


def test_collect_postings_excludes_unrelated_titles_and_counts_them():
    state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore"),
        "messages": [ToolMessage(
            content=json.dumps({"results": [
                {"posting_id": "relevant", "title": "Senior Data Analyst", "location": "Pune"},
                {"posting_id": "irrelevant", "title": "Sales Representative", "location": "Pune"},
            ]}),
            tool_call_id="search-call",
        )],
    }

    result = collect_postings(state)

    assert [posting.posting_id for posting in result["postings"]] == ["relevant"]
    assert result["irrelevant_posting_ids"] == ["irrelevant"]


def test_relevance_filter_accepts_planned_title_variants():
    posting = JobPosting(posting_id="1", title="Business Intelligence Analyst", location="Pune")
    plan = SearchPlan(
        title_variants=["Business Intelligence Analyst"], location_query="Pune",
        country_code="in", posted_within_days=30, rationale="Relevant title variant",
    )

    assert _posting_matches_role(posting, "Data Analyst", plan)


def test_relevance_filter_keeps_full_role_phrase_with_other_context_words():
    posting = JobPosting(
        posting_id="1",
        title="Product Development Data Analyst and Client Reporting Specialist",
        location="Bangalore",
    )

    assert _posting_matches_role(posting, "Data Analyst", None)


@pytest.mark.parametrize("title", [
    "Data Scientist",
    "AWS Data Engineer",
    "Business Analyst",
    "Power BI Architect",
    "Data Science Analyst",
])
def test_data_analyst_filter_rejects_adjacent_occupations(title):
    posting = JobPosting(posting_id="adjacent", title=title, location="Bangalore")

    assert not _posting_matches_role(posting, "Data Analyst", None)


def test_posting_count_routes_to_analysis_after_retry_budget():
    state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", target_postings=100),
        "postings": [],
        "search_attempt": 2,
    }

    assert route_posting_count(state) == "analyse"


def test_posting_count_broadens_when_evidence_is_sparse():
    state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", target_postings=100),
        "postings": [],
        "search_attempt": 0,
    }

    assert route_posting_count(state) == "broaden"


def test_posting_count_honors_requested_target_above_twenty():
    request = HiringRequest(role="Data Analyst", location="Bangalore", target_postings=50)
    state = {
        "request": request,
        "postings": [
            JobPosting(posting_id=str(index), title="Analyst", location="Bangalore")
            for index in range(25)
        ],
        "search_attempt": 0,
    }

    assert route_posting_count(state) == "broaden"
    state["postings"].extend(
        JobPosting(posting_id=str(index), title="Analyst", location="Bangalore")
        for index in range(25, 50)
    )
    assert route_posting_count(state) == "analyse"


def test_assess_request_normalizes_foreign_model_instance():
    LegacyHiringRequest = create_model(
        "HiringRequest",
        role=(str, "Analyst"),
        location=(str, "Pune"),
        country_code=(str, "in"),
        target_postings=(int, 50),
        posted_within_days=(int, 30),
    )
    result = assess_request({"request": LegacyHiringRequest()})

    assert result["request"].role == "Analyst"
    assert result["request"].location == "Pune"


def test_salary_coverage_reports_currency_and_prediction_status():
    postings = [
        JobPosting(
            posting_id="1", title="Analyst", location="Pune", salary_min=800000,
            salary_max=1200000, salary_currency="INR", salary_is_estimated=False,
        ),
        JobPosting(
            posting_id="2", title="Analyst", location="Pune", salary_min=900000,
            salary_max=1400000, salary_currency="INR", salary_is_estimated=True,
        ),
        JobPosting(posting_id="3", title="Analyst", location="Pune"),
    ]

    result = _salary_coverage(postings, "in")

    assert result["reported_count"] == 2
    assert result["currency_counts"] == {"INR": 2}
    assert result["prediction_counts"] == {
        "predicted": 1, "not_marked_predicted": 1, "status_unknown": 0,
    }
    assert result["period_known_count"] == 0
    assert result["salary_statistics"] == []


def test_salary_statistics_use_only_comparable_currency_period_groups():
    postings = [
        JobPosting(posting_id="1", title="Analyst", location="Pune", salary_min=80, salary_max=120,
                   salary_currency="INR", salary_period="annual"),
        JobPosting(posting_id="2", title="Analyst", location="Pune", salary_min=100, salary_max=140,
                   salary_currency="INR", salary_period="year"),
        JobPosting(posting_id="3", title="Analyst", location="Pune", salary_min=1000, salary_max=2000,
                   salary_currency="USD", salary_period="month"),
        JobPosting(posting_id="4", title="Analyst", location="Pune", salary_min=50, salary_max=70,
                   salary_currency="INR"),
    ]

    result = _salary_coverage(postings, "in")
    yearly = next(group for group in result["salary_statistics"] if group["period"] == "year")
    monthly = next(group for group in result["salary_statistics"] if group["period"] == "month")

    assert result["comparable_posting_count"] == 3
    assert yearly["median"] == 110
    assert yearly["middle_50_percent"] == {"p25": 105, "p75": 115}
    assert monthly["currency"] == "USD"
    assert _salary_band(result).startswith("Insufficient comparable salary data")


def test_salary_band_requires_five_comparable_postings_per_group():
    salary = {
        "salary_statistics": [{
            "currency": "INR", "period": "month", "posting_count": 4,
            "median": 100, "middle_50_percent": {"p25": 90, "p75": 110},
        }]
    }

    assert _salary_band(salary).startswith("Insufficient comparable salary data")
    salary["salary_statistics"][0]["posting_count"] = 5
    assert _salary_band(salary).startswith("INR month: median 100")


def test_posting_recency_counts_age_buckets_and_unknown_dates():
    postings = [
        JobPosting(posting_id="1", title="Analyst", location="Pune", posted_at="2026-12-13T10:00:00Z"),
        JobPosting(posting_id="2", title="Analyst", location="Pune", posted_at="2026-12-04T10:00:00Z"),
        JobPosting(posting_id="3", title="Analyst", location="Pune", posted_at="2026-11-01T10:00:00Z"),
        JobPosting(posting_id="4", title="Analyst", location="Pune", posted_at="not-a-date"),
        JobPosting(posting_id="5", title="Analyst", location="Pune"),
    ]

    result = _posting_recency(postings, today=date(2026, 12, 13))

    assert result["counts"] == {
        "within_7_days": 1, "8_to_30_days": 1, "older_than_30_days": 1,
        "unknown_or_invalid": 2, "future_dated": 0,
    }
    assert result["dated_posting_count"] == 3
    assert result["newest_posted_date"] == "2026-12-13"


def test_analysis_batches_more_than_two_hundred_postings(monkeypatch):
    class FakeModel:
        def __init__(self):
            self.batch_sizes = []

        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            rows = json.loads(messages[-1].content)
            self.batch_sizes.append(len(rows))
            return SkillBatch(
                postings=[PostingSkills(posting_id=row["posting_id"], skills=["SQL"]) for row in rows]
            )

    fake_model = FakeModel()
    monkeypatch.setattr("joveo_scout.providers.create_model", lambda *_: fake_model)
    builder = StateGraph(ScoutState)
    builder.add_node("prepare", analyse_market)
    builder.add_node("analyse_skill_batch", analyse_skill_batch)
    builder.add_node("finalize", finalize_market_analysis)
    builder.add_edge(START, "prepare")
    builder.add_conditional_edges("prepare", dispatch_skill_batches, {"finalize": "finalize"})
    builder.add_edge("analyse_skill_batch", "finalize")
    builder.add_edge("finalize", END)
    graph = builder.compile()
    postings = [
        JobPosting(posting_id=str(index), title="Analyst", location="Bangalore")
        for index in range(205)
    ]

    result = graph.invoke(
        {"request": HiringRequest(role="Analyst", location="Bangalore"), "postings": postings}
    )

    assert sorted(fake_model.batch_sizes) == [5, 100, 100]
    assert result["analysis"]["posting_count"] == 205
    assert result["analysis"]["skills"] == [("SQL", 205)]


def test_invalid_search_plan_uses_request_fallback(monkeypatch):
    class FakeModel:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return {"title_variants": [], "location_query": ""}

    monkeypatch.setattr("joveo_scout.providers.create_model", lambda *_: FakeModel())
    result = plan_search({"request": HiringRequest(role="Analyst", location="Pune")})

    assert result["search_plan"].title_variants == ["Analyst"]
    assert result["search_plan"].location_query == "Pune"
    assert "invalid" in result["warnings"][0]


def test_invalid_skill_batch_is_skipped_with_warning(monkeypatch):
    class FakeModel:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return {"postings": [{"posting_id": "unknown", "skills": ["SQL"]}]}

    monkeypatch.setattr("joveo_scout.providers.create_model", lambda *_: FakeModel())
    batch_result = analyse_skill_batch({
        "skill_batch": [{"posting_id": "known", "title": "Analyst", "description": ""}],
        "batch_index": 0,
    })
    result = finalize_market_analysis({
        "analysis": {"skills": [], "skill_evidence": []},
        "skill_batch_results": batch_result["skill_batch_results"],
    })

    assert result["analysis"]["skills"] == []
    assert "invalid response" in result["warnings"][0]


def test_skill_batch_missing_a_posting_is_rejected(monkeypatch):
    class FakeModel:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return SkillBatch(postings=[])

    monkeypatch.setattr("joveo_scout.providers.create_model", lambda *_: FakeModel())
    result = analyse_skill_batch({
        "skill_batch": [
            {"posting_id": "one", "title": "Analyst", "description": "SQL"},
            {"posting_id": "two", "title": "Analyst", "description": "Python"},
        ],
        "batch_index": 0,
    })

    assert result["skill_batch_results"][0]["rows"] == []
    assert "invalid response" in result["skill_batch_results"][0]["warning"]


def test_brief_caps_confidence_to_cited_sample_and_withholds_salary(monkeypatch):
    postings = [
        JobPosting(
            posting_id=str(index),
            title="Analyst",
            location="Bangalore",
            source_url=f"https://www.adzuna.in/jobs/{index}",
        )
        for index in range(2)
    ]
    model_brief = MarketBrief(
        summary="The sample contains a small set of postings. Treat the findings as directional.",
        insights=[
            Insight(
                finding="SQL appears in the sample.",
                confidence="High",
                postings_behind=200,
                evidence=["0", "1", "not-a-real-posting"],
            )
        ],
        recommended_title="Analyst",
        salary_band="INR 1-2 million",
        salary_basis="Model estimate",
        top_skills=["SQL"],
        hiring_outlook="Competitive",
        hiring_outlook_reason="Small example.",
        postings_analysed=200,
    )

    class FakeModel:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return model_brief

    monkeypatch.setattr("joveo_scout.providers.create_model", lambda *_: FakeModel())
    result = write_brief(
        {
            "request": HiringRequest(role="Analyst", location="Bangalore"),
            "postings": postings,
            "analysis": {},
        }
    )

    insight = result["brief"].insights[0]
    assert insight.confidence == "Low"
    assert insight.postings_behind == 2
    assert insight.evidence == ["0", "1"]
    assert result["brief"].salary_band.startswith("Insufficient comparable salary data")
    assert len(result["posting_sources"]) == 2
    assert "Low <20" in result["brief"].insights[0].confidence_basis
    assert any("do not measure candidate supply" in item for item in result["brief"].limitations)


def test_brief_uses_computed_skill_counts_links_evidence_and_withholds_small_salary_group(monkeypatch):
    postings = [
        JobPosting(
            posting_id="p1", title="Data Analyst", company="Acme", location="Bangalore",
            source_url="https://example.com/jobs/p1", salary_min=1_200_000,
            salary_max=2_000_000, salary_currency="INR", salary_period="month",
        ),
        JobPosting(
            posting_id="p2", title="Senior Data Analyst", company="Acme", location="Bangalore",
            source_url="https://example.com/jobs/p2",
        ),
    ]
    generated = MarketBrief(
        summary="Two matching postings are in this test sample. Salary evidence is sparse.",
        insights=[Insight(
            finding="SQL appears in one posting.", confidence="High", evidence_consistency="consistent",
            postings_behind=1, evidence=["p1"],
        )],
        recommended_title="Data Analyst", salary_band="Model-invented band", salary_basis="Model basis",
        top_skills=["Unverified Skill"], hiring_outlook="Hard to fill",
        hiring_outlook_reason="The model selected this category.", postings_analysed=2,
    )

    class FakeModel:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return generated

    monkeypatch.setattr("joveo_scout.providers.create_model", lambda *_: FakeModel())
    salary = _salary_coverage(postings, "in")
    result = write_brief({
        "request": HiringRequest(role="Data Analyst", location="Bangalore", target_postings=2),
        "postings": postings,
        "analysis": {
            "salary": salary,
            "employers": [("Acme", 2)],
            "employer_total_count": 1,
            "recency": {
                "as_of_utc_date": "2026-12-13",
                "counts": {"within_7_days": 1, "8_to_30_days": 1, "older_than_30_days": 0,
                           "unknown_or_invalid": 0, "future_dated": 0},
            },
            "skills": [("SQL", 1)],
            "skill_evidence": [{"skill": "SQL", "posting_ids": ["p1"]}],
            "skills_analyzed_posting_count": 2,
        },
    })

    brief = result["brief"]
    assert brief.salary_band.startswith("Insufficient comparable salary data")
    assert brief.top_skills == ["SQL"]
    assert brief.skill_evidence[0].postings_mentioning == 1
    assert brief.skill_evidence[0].postings_in_skill_analysis == 2
    assert brief.skill_evidence[0].evidence == ["p1"]
    assert brief.employer_counts[0].postings == 2
    assert brief.hiring_outlook == "Competitive"
    assert brief.hiring_outlook_confidence == "Low"
    assert "[p1](https://example.com/jobs/p1)" in result["output_markdown"]
    assert "ID `p1`" in result["output_markdown"]
    assert "**SQL:** 1/2 postings (50.0%)" in result["output_markdown"]


def test_invalid_brief_response_produces_conservative_fallback(monkeypatch):
    class FakeModel:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return {"summary": "incomplete"}

    monkeypatch.setattr("joveo_scout.providers.create_model", lambda *_: FakeModel())
    posting = JobPosting(
        posting_id="abc",
        title="Analyst",
        location="Pune",
        source_url="https://www.adzuna.in/jobs/abc",
    )
    result = write_brief(
        {
            "request": HiringRequest(role="Analyst", location="Pune"),
            "postings": [posting],
            "asked_questions": ["Where?"],
            "received_answers": ["Pune"],
            "analysis": {},
        }
    )

    assert result["brief"].postings_analysed == 1
    assert result["brief"].questions_asked == ["Where?"]
    assert result["brief"].answers_received == ["Pune"]
    assert "Questions asked: Where?" in result["output_markdown"]
    assert result["brief"].insights == []
    assert result["posting_sources"][0]["posting_id"] == "abc"
    assert "invalid" in result["warnings"][0]


@pytest.mark.parametrize("summary", [
    "Only one sentence.",
    "This has two sentences. This is valid.",
    "This has three sentences. This is also valid. It stays concise.",
    "This has four sentences. This is too many. Keep it concise. One more.",
])
def test_market_brief_summary_requires_two_or_three_sentences(summary):
    values = {
        "summary": summary,
        "insights": [],
        "recommended_title": "Analyst",
        "salary_band": "Unknown",
        "salary_basis": "No comparable data",
        "top_skills": [],
        "hiring_outlook": "Competitive",
        "hiring_outlook_reason": "Limited evidence.",
        "postings_analysed": 0,
    }

    if summary.startswith("Only") or summary.startswith("This has four"):
        with pytest.raises(ValueError, match="2 or 3 sentences"):
            MarketBrief(**values)
    else:
        assert MarketBrief(**values).summary == summary


def test_market_brief_requires_one_sentence_for_outlook_reason():
    from pydantic import ValidationError

    values = {
        "summary": "Two sentence summary. This is valid.",
        "insights": [],
        "recommended_title": "Analyst",
        "salary_band": "Unknown",
        "salary_basis": "No comparable data",
        "top_skills": [],
        "hiring_outlook": "Competitive",
        "hiring_outlook_reason": "Evidence supports competition. The signal is directional.",
        "postings_analysed": 0,
    }
    with pytest.raises(ValidationError, match="exactly one sentence"):
        MarketBrief(**values)
    values["hiring_outlook_reason"] = "Evidence is mixed.\nFurther review is needed."
    with pytest.raises(ValidationError, match="one line"):
        MarketBrief(**values)


def test_skill_counts_merge_case_variants_once_per_posting():
    result = finalize_market_analysis({
        "analysis": {},
        "skill_batch_results": [{"rows": [
            {"posting_id": "a", "skills": ["Data Analytics", "data analytics"]},
            {"posting_id": "b", "skills": ["DATA ANALYTICS"]},
        ]}],
    })
    assert result["analysis"]["skills"] == [("Data Analytics", 2)]
    assert result["analysis"]["skill_evidence"][0]["posting_ids"] == ["a", "b"]
