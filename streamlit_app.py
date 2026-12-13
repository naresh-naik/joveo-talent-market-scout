from __future__ import annotations

import json
import uuid
from pathlib import Path

import streamlit as st
from langgraph.types import Command

from joveo_scout.config import get_settings
from joveo_scout.graph import _salary_coverage, build_graph
from joveo_scout.preferences import load_preferred_currency, save_preferred_currency
from joveo_scout.schemas import HiringRequest, JobPosting, MarketBrief
from joveo_scout.snapshot import render_recruiter_snapshot


st.set_page_config(page_title="Joveo Talent Market Scout", page_icon="🔎", layout="wide")
st.markdown(
    """
    <style>
      .stApp { background: #f3f6f8; color: #142734; }
      .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
      [data-testid="stMetric"] { background: white; border: 1px solid #dce6e9;
        border-radius: 14px; padding: 16px 18px; box-shadow: 0 4px 16px #16323b0a; }
      div.stButton > button[kind="primaryFormSubmit"],
      div.stButton > button[kind="primary"] { background: #087f75; border: 0; }
      div.stButton > button[kind="primaryFormSubmit"]:hover,
      div.stButton > button[kind="primary"]:hover { background: #06675f; }
      [data-testid="stStatusWidget"] { border-radius: 12px; }
      h1, h2, h3 { color: #102a36; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div style="background:linear-gradient(115deg,#102a36 0%,#145e60 70%,#087f75 100%);
      border-radius:20px;padding:28px 32px;margin:0 0 22px;color:#fff">
      <div style="font-size:12px;letter-spacing:.16em;text-transform:uppercase;color:#a8e4d8">
        JOVEO · TALENT INTELLIGENCE
      </div>
      <div style="font-size:34px;font-weight:700;line-height:1.15;margin:8px 0">
        Talent Market Scout
      </div>
      <div style="font-size:16px;color:#e1f1ed;max-width:760px">
        Turn a hiring brief into a sourced view of demand, compensation, and skills.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "Adzuna job data · AI-assisted analysis with source-linked evidence"
)


@st.cache_resource
def get_graph():
    return build_graph()


def interrupt_value(result: dict) -> dict | None:
    items = result.get("__interrupt__", ())
    if not items:
        return None
    first = items[0]
    return getattr(first, "value", first if isinstance(first, dict) else None)


def render_result(result: dict) -> None:
    if result.get("error"):
        st.error(result["error"])
        return
    for warning in result.get("warnings", []):
        st.warning(warning)
    brief = result.get("brief")
    if brief is None:
        st.info("The run paused or ended before the brief was produced.")
        return
    analysis = result.get("analysis", {})
    salary_analysis = analysis.get("salary", {})
    snapshot_tab, brief_tab, evidence_tab = st.tabs(
        ["Recruiter snapshot", "Market brief", "Evidence postings"]
    )
    with snapshot_tab:
        render_recruiter_snapshot(brief, result)
    with brief_tab:
        st.caption("Required assessment output. The summary, insights, recommendations, outlook, and run notes are preserved below.")
        st.markdown(result.get("output_markdown", ""))
        if brief.postings_analysed:
            st.info(
                brief.salary_basis
            )
        pay_count = sum(
            1 for row in result.get("posting_sources", [])
            if row.get("salary_min") is not None or row.get("salary_max") is not None
        )
        with st.expander("Pay data coverage", expanded=bool(pay_count)):
            prediction_counts = salary_analysis.get("prediction_counts", {})
            currency_counts = salary_analysis.get("currency_counts", {})
            st.write(
                f"Salary bounds appear in {pay_count} of {brief.postings_analysed} matching postings. "
                f"Currency counts: {currency_counts or 'none disclosed'}."
            )
            st.caption(
                f"Adzuna marked {prediction_counts.get('predicted', 0)} values as predicted, "
                f"{prediction_counts.get('not_marked_predicted', 0)} as not predicted, and "
                f"{prediction_counts.get('status_unknown', 0)} with unknown status. "
                f"Explicit-period salary data are available for "
                f"{salary_analysis.get('comparable_posting_count', 0)} postings. "
                "A market band is shown only when one currency/pay-period group has at least 5 postings; "
                "smaller groups remain visible as individual listing evidence."
            )
    with evidence_tab:
        sources = result.get("posting_sources", [])
        if sources:
            display_rows = [
                {
                    "Posting ID": row["posting_id"],
                    "Title": row["title"], "Employer": row["company"],
                    "Location": row["location"], "Posted": row["posted_at"],
                    "Salary listed": "Yes" if row.get("salary_min") is not None or row.get("salary_max") is not None else "No",
                    "Min (local currency)": row.get("salary_min"),
                    "Max (local currency)": row.get("salary_max"),
                    "Pay period": row.get("salary_period") or "Not provided",
                    "Predicted by Adzuna": (
                        "Yes" if row.get("salary_is_estimated") is True
                        else "No" if row.get("salary_is_estimated") is False
                        else "Unknown"
                    ),
                    "Adzuna": row["source_url"],
                }
                for row in sources
            ]
            st.dataframe(
                display_rows,
                width="stretch",
                hide_index=True,
                column_config={"Adzuna": st.column_config.LinkColumn("Adzuna", display_text="Adzuna")},
            )
        else:
            st.info("No postings were retrieved for this request.")
    left, right = st.columns(2)
    left.download_button(
        "Download Markdown",
        data=result.get("output_markdown", ""),
        file_name="talent-market-brief.md",
        mime="text/markdown",
    )
    right.download_button(
        "Download JSON",
        data=json.dumps(
            {"brief": brief.model_dump(mode="json"), "postings": result.get("posting_sources", [])},
            indent=2,
        ),
        file_name="talent-market-brief.json",
        mime="application/json",
    )


def run_with_progress(graph, input_value: dict, config: dict) -> dict:
    labels = {
        "assess_request": "Checking the role and location",
        "clarify": "Waiting for clarification",
        "apply_clarification": "Applying your clarification",
        "plan_search": "Planning job title searches with the selected AI model",
        "approve_search_plan": "Waiting for search-plan approval",
        "search_agent": "Choosing the next search",
        "tools": "Fetching live listings from Adzuna",
        "collect_postings": "Collecting and deduplicating listings",
        "broaden_search": "Broadening the search because results are sparse",
        "analyse_market": "Analyzing listings, skills, employers, and salary data",
        "analyse_skill_batch": "Extracting skills from posting batches",
        "finalize_market_analysis": "Checking skill counts and evidence IDs",
        "write_brief": "Writing the structured market brief",
    }
    with st.status("Starting the research workflow…", expanded=True) as progress:
        for update in graph.stream(input_value, config=config, stream_mode="updates"):
            for node, output in update.items():
                label = labels.get(node, "Continuing the research workflow")
                progress.update(label=label, state="running")
                st.write(f"✓ {label}")
                if node == "plan_search" and output.get("search_plan"):
                    plan = output["search_plan"]
                    st.caption(
                        f"Search terms: {', '.join(plan.title_variants)} · "
                        f"Location: {plan.location_query} · "
                        f"Date window: {plan.posted_within_days} days"
                    )
                elif node == "collect_postings":
                    matching = len(output.get("postings", []))
                    excluded = len(output.get("irrelevant_posting_ids", []))
                    st.caption(
                        f"{matching} role-matching listings retained · "
                        f"{excluded} title mismatches excluded"
                    )
                elif node == "analyse_market" and output.get("analysis"):
                    analysis = output["analysis"]
                    skills = analysis.get("skills", [])[:5]
                    skill_names = ", ".join(skill for skill, _ in skills) or "None identified"
                    st.caption(
                        f"Analyzed {analysis.get('posting_count', 0)} postings · "
                        f"Leading extracted skills: {skill_names}"
                    )

        snapshot = graph.get_state(config)
        interrupts = [item for task in snapshot.tasks for item in task.interrupts]
        progress.update(
            label="Clarification needed" if interrupts else "Research workflow finished",
            state="complete",
            expanded=bool(interrupts),
        )
    result = dict(snapshot.values)
    if interrupts:
        result["__interrupt__"] = interrupts
    return result


def render_saved_run() -> None:
    """Let reviewers explore a real report without access to provider credentials."""
    samples = {
        "Data Analyst · Bangalore": "clear_request",
        "Engineer · Texas → Software Engineer · Austin": "ambiguous_request",
    }
    choice = st.radio("Explore a saved run", list(samples), horizontal=True)
    path = Path(__file__).parent / "samples" / samples[choice]
    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    brief = MarketBrief.model_validate(data["brief"])
    request = HiringRequest.model_validate(data["resolved_request"])
    postings = [JobPosting.model_validate(row) for row in data["postings"]]
    st.caption("Saved demonstration · Live search requires model and Adzuna credentials.")
    if brief.questions_asked:
        with st.expander("View the clarification exchange"):
            for question, answer in zip(brief.questions_asked, brief.answers_received):
                st.write(question)
                st.write(f"**Answer** · {answer}")
    render_result({
        "request": request,
        "brief": brief,
        "posting_sources": data["postings"],
        "output_markdown": path.with_suffix(".md").read_text(encoding="utf-8"),
        "analysis": {"salary": _salary_coverage(postings, request.country_code)},
    })


if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "paused" not in st.session_state:
    st.session_state.paused = None
if "result" not in st.session_state:
    st.session_state.result = None

settings = get_settings()
if not getattr(settings, f"{settings.ai_provider}_api_key") and not settings.adzuna_app_id:
    render_saved_run()
    st.stop()

preferred_currency = load_preferred_currency() or "INR"
with st.sidebar:
    st.header("Configuration")
    active_models = {
        "openai": settings.openai_model,
        "gemini": settings.gemini_model,
        "grok": settings.grok_model,
    }
    st.write(f"AI provider: {settings.ai_provider.title()}")
    st.write(f"Model: {active_models[settings.ai_provider]}")
    st.write(f"Adzuna country code: {settings.adzuna_country}")
    provider_keys = {
        "openai": settings.openai_api_key,
        "gemini": settings.gemini_api_key,
        "grok": settings.grok_api_key,
    }
    if not provider_keys[settings.ai_provider]:
        st.warning(f"Add the {settings.ai_provider.upper()} API key to the local .env file to run the agent.")
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        st.warning("Add Adzuna credentials to .env to retrieve real job postings.")

with st.form("hiring_request"):
    st.subheader("Build a hiring market brief")
    st.caption("Start with the sample values, or edit them to explore another role and location.")
    role = st.text_input("Role", value="Data Analyst")
    location = st.text_input("Location", value="Bangalore")
    country_code = st.text_input(
        "Adzuna country code", value=settings.adzuna_country, max_chars=2,
        help="Two-letter code supported by Adzuna, such as in, us, or gb.",
    )
    seniority = st.text_input("Seniority (optional)", value="Mid-level")
    work_mode = st.selectbox(
        "Work mode (optional)",
        options=["Not specified", "Remote", "Hybrid", "On-site"],
        index=0,
        help="Use this preference to guide the hiring request; leave unspecified if flexible.",
    )
    currency = st.text_input("Preferred currency (optional)", value=preferred_currency)
    col_a, col_b = st.columns(2)
    target_postings = col_a.number_input("Target postings", min_value=10, max_value=500, value=50)
    posted_within_days = col_b.number_input(
        "Posted within (days)", min_value=1, max_value=365, value=30
    )
    submitted = st.form_submit_button("Start market research", type="primary")

if submitted:
    if not provider_keys[settings.ai_provider]:
        st.error(f"{settings.ai_provider.upper()}_API_KEY is required. Add it to .env and restart the app.")
    else:
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.paused = None
        st.session_state.result = None
        request = HiringRequest(
            role=role,
            location=location,
            country_code=country_code.strip().lower() or settings.adzuna_country,
            seniority=seniority or None,
            work_mode=(
                {"Remote": "remote", "Hybrid": "hybrid", "On-site": "onsite"}.get(work_mode)
            ),
            currency=currency or None,
            target_postings=int(target_postings),
            posted_within_days=int(posted_within_days),
        )
        save_preferred_currency(currency)
        try:
            result = run_with_progress(
                get_graph(),
                {"request": request.model_dump()},
                {"configurable": {"thread_id": st.session_state.thread_id}},
            )
            pending = interrupt_value(result)
            if pending:
                st.session_state.paused = pending
            else:
                st.session_state.result = result
        except Exception:
            st.error("Could not complete the run. Check provider credentials, quotas and availability.")

if st.session_state.paused:
    pending = st.session_state.paused
    if pending.get("kind") == "search_plan_approval":
        st.subheader("Review search plan")
        proposed = pending["search_plan"]
        st.caption("Edit the plan if needed. No job listings are fetched until you approve it.")
        with st.form("search_plan_approval"):
            variants = st.text_input("Job title variants (comma-separated)", value=", ".join(proposed["title_variants"]))
            plan_location = st.text_input("Search location", value=proposed["location_query"])
            plan_country = st.text_input("Country code", value=proposed["country_code"], max_chars=2)
            plan_days = st.number_input("Posted within (days)", min_value=1, max_value=365, value=proposed["posted_within_days"])
            answers = {
                "title_variants": [value.strip() for value in variants.split(",") if value.strip()],
                "location_query": plan_location.strip(),
                "country_code": plan_country.strip().lower(),
                "posted_within_days": int(plan_days),
                "rationale": proposed["rationale"],
            }
            resumed = st.form_submit_button("Approve plan and fetch postings", type="primary")
    else:
        st.subheader("Clarification needed")
        questions = pending.get("questions", [])
        st.caption("Enter the intended role or place. To keep a whole region, repeat its name. The graph resumes on the same thread.")
        with st.form("clarifications"):
            answers = {}
            for index, question in enumerate(questions):
                key = "role" if "kind of" in question.lower() or "job role" in question.lower() else "location"
                answers[key] = st.text_input(question, key=f"clarification_{index}")
            resumed = st.form_submit_button("Resume research", type="primary")
    if resumed:
        try:
            result = run_with_progress(
                get_graph(),
                Command(resume=answers),
                {"configurable": {"thread_id": st.session_state.thread_id}},
            )
            pending = interrupt_value(result)
            if pending:
                st.session_state.paused = pending
            else:
                st.session_state.paused = None
                st.session_state.result = result
            st.rerun()
        except Exception:
            st.error("Could not resume the run. Check provider access and try again.")

if st.session_state.result:
    render_result(st.session_state.result)

st.divider()
st.caption(
    "Market and salary information is sourced from the Adzuna API. "
    "See the Adzuna attribution and terms before sharing results."
)
