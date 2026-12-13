"""Read-only recruiter view of an existing market research run."""

import json
from collections import Counter
from html import escape

import streamlit as st
from langchain_core.messages import ToolMessage

from .graph import MIN_SALARY_BENCHMARK_POSTINGS, _salary_coverage
from .schemas import JobPosting, MarketBrief


_STYLE = """
<style>
.scout-snapshot {color:#153441; font-size:15px; line-height:1.45; overflow-wrap:anywhere}
.scout-snapshot .panel {background:white; border:1px solid #d9e4e8; border-radius:16px; padding:20px}
.scout-snapshot .lead {background:#10343f; color:white; padding:23px 25px; border-radius:16px}
.scout-snapshot .eyebrow {font-size:12px; font-weight:700; letter-spacing:.09em; text-transform:uppercase}
.scout-snapshot .lead .eyebrow {color:#99e6d4}
.scout-snapshot .headline {font-size:clamp(21px,2vw,27px); font-weight:650; line-height:1.25; margin:9px 0}
.scout-snapshot .note {color:#506672; font-size:14px; margin-top:5px}
.scout-snapshot .lead .note {color:#d0e3e7}
.scout-snapshot .grid {display:grid; gap:14px; grid-template-columns:repeat(3,minmax(0,1fr)); margin-top:14px}
.scout-snapshot .metrics {border-top:1px solid #41616b; padding-top:15px; margin-top:19px;
  grid-template-columns:repeat(4,minmax(0,1fr)); color:#d0e3e7; font-size:14px}
.scout-snapshot .metrics strong {display:block; color:white; font-size:24px; line-height:1.25}
.scout-snapshot .panel .eyebrow {color:#086f66}
.scout-snapshot .title {font-size:18px; font-weight:650; margin:5px 0}
.scout-snapshot .row {display:flex; justify-content:space-between; gap:8px; margin-top:12px; font-size:14px}
.scout-snapshot .value {white-space:nowrap; font-variant-numeric:tabular-nums; font-weight:600}
.scout-snapshot .track {height:7px; border-radius:6px; background:#edf2f5; margin-top:5px}
.scout-snapshot .track div {height:100%; border-radius:6px; background:#098579}
.scout-snapshot .pair {grid-template-columns:repeat(2,minmax(0,1fr))}
.scout-snapshot .salary {margin-top:14px}
.scout-snapshot .range {height:8px; background:#d4eeea; border-radius:5px; margin:12px 0; position:relative}
.scout-snapshot .range i {position:absolute; background:#086f66; width:4px; height:16px; top:-4px}
.scout-snapshot {container-type:inline-size}
@container (max-width:760px) {
 .scout-snapshot .grid {grid-template-columns:1fr}
 .scout-snapshot .metrics {grid-template-columns:repeat(2,minmax(0,1fr))}
}
</style>
"""


def _bars(rows, total):
    return "".join(
        f'<div class="row"><span>{escape(label)}</span><span class="value">{value}</span></div>'
        f'<div class="track"><div style="width:{min(100, count * 100 / max(total, 1)):.2f}%"></div></div>'
        for label, count, value in rows
    )


def _panel(label, title, note, body=""):
    return (
        f'<div class="panel"><div class="eyebrow">{escape(label)}</div>'
        f'<div class="title">{escape(title)}</div><div class="note">{escape(note)}</div>{body}</div>'
    )


def _pay_range(group):
    quartiles = group["middle_50_percent"]
    low, high = quartiles["p25"], quartiles["p75"]
    median = group["median"]
    marker = 50 if high == low else (median - low) * 100 / (high - low)
    label = f'{group["currency"]} per {group["period"]} · {group["posting_count"]} postings'
    return (
        f'<div class="row"><b>{escape(label)}</b></div>'
        f'<div class="range"><i style="left:calc({marker:.2f}% - 2px)"></i></div>'
        f'<div class="row"><span>P25 {low:,.0f}</span><b>Median {median:,.0f}</b>'
        f'<span>P75 {high:,.0f}</span></div>'
    )


def _dashboard(brief: MarketBrief, result: dict) -> str:
    sources = result.get("posting_sources", [])
    request = result.get("request")
    plan = result.get("search_plan")
    analysis = result.get("analysis", {})
    count = brief.postings_analysed
    employers = {
        name for row in sources if (name := (row.get("company") or "").strip())
        and name.casefold() != "not disclosed"
    }
    employer_count = analysis.get("employer_total_count", len(employers))
    salary = analysis.get("salary")
    if salary is None:
        salary = _salary_coverage([JobPosting.model_validate(row) for row in sources],
                                  getattr(request, "country_code", "unknown"))
    minimum = MIN_SALARY_BENCHMARK_POSTINGS
    groups = [g for g in salary.get("salary_statistics", []) if g["posting_count"] >= minimum]
    usable = sum(g["posting_count"] for g in groups)
    bounds = salary.get("reported_count", 0)
    periods = salary.get("period_known_count", 0)
    skills = sorted(brief.skill_evidence, key=lambda skill: -skill.postings_mentioning)
    recency = brief.recency_counts
    recent = recency.get("within_7_days", 0) + recency.get("8_to_30_days", 0)
    context = " · ".join(filter(None, [
        getattr(request, "role", "") or brief.recommended_title,
        getattr(plan, "location_query", "") or getattr(request, "location", ""),
        f"As of {brief.recency_as_of_utc_date} UTC" if brief.recency_as_of_utc_date else "",
    ]))
    if not count:
        action = "Broaden the search before setting requirements or pay."
    elif not skills:
        action = "Review more job descriptions before choosing required skills."
    else:
        lead = skills[0]
        action = (f"{lead.postings_mentioning} of {lead.postings_in_skill_analysis} analyzed postings "
                  f"mention {lead.skill}. Confirm whether it’s essential.")
    pay_action = ("Review the pay benchmark below." if groups
                  else "Verify compensation before publishing a range.")
    if count:
        action += " " + pay_action
    metrics = [
        (count, "Matching postings"), (employer_count, "Named employers"),
        (recent if recency else "—", "Posted in the last 30 days"), (usable, "Postings used for pay"),
    ]
    numbers = "".join(f"<div><strong>{value}</strong>{name}</div>" for value, name in metrics)
    header = f"""
    <div class="lead"><div class="eyebrow">{escape(context or 'Recruiter snapshot')}</div>
    <div class="headline">{escape(action)}</div>
    <div class="note">Hiring difficulty · Low confidence. Listings show employer activity.
    Candidate supply and time to hire are unknown.</div>
    <div class="grid metrics">{numbers}</div></div>"""
    title = brief.recommended_title if count else ""
    title_count = sum(row["title"].strip().casefold() == title.strip().casefold() for row in sources)
    title_note = (f"{title_count} of {count} matches use this exact title. Compare the most common titles before choosing one."
                  if title else "Check the role and location, then try a wider date window.")
    titles = Counter(row["title"].strip() for row in sources if row.get("title"))
    title_rows = [(name, n, n) for name, n in titles.most_common(4)]
    title_panel = _panel("Suggested title", title or "Revisit the search", title_note,
                         _bars(title_rows, count))
    skill_note = (f"Based on {brief.skills_analyzed_postings} of {count} postings. Confirm priorities with the hiring manager."
                  if skills else f"No supported skills from {brief.skills_analyzed_postings} analyzed postings.")
    skill_rows = [(s.skill, s.postings_mentioning, f"{s.postings_mentioning} · {s.share_percent:g}%")
                  for s in skills[:5]]
    skill_panel = _panel("Skills", "Most mentioned" if skills else "Insufficient evidence",
                         skill_note, _bars(skill_rows, brief.skills_analyzed_postings))
    pay_note = f"A range requires {minimum} postings in one currency and pay period."
    if not groups and count:
        pay_note += " Confirm base pay and payment frequency with employers."
    pay_rows = [("Pay listed", bounds, bounds), ("Period specified", periods, periods),
                ("In eligible groups", usable, usable)]
    pay_panel = _panel("Compensation", "Benchmark available" if groups else "No reliable range",
                       pay_note, _bars(pay_rows, count) if count else "")
    employer_rows = [(e.employer, e.postings, e.postings) for e in brief.employer_counts]
    employer_panel = _panel("Employer activity", "Top employers by posting count",
                            "Share of all matching postings." if employer_rows else "No named employers available.",
                            _bars(employer_rows, count))
    ages = [("0–7 days", "within_7_days"), ("8–30 days", "8_to_30_days"),
            ("Over 30 days", "older_than_30_days"), ("Date unknown", "unknown_or_invalid"),
            ("Future date", "future_dated")]
    age_rows = [(label, recency[key], recency[key]) for label, key in ages if recency.get(key)]
    age_panel = _panel("Posting age", "When employers posted",
                       "Share of all matching postings." if age_rows else "No posting timeline available.",
                       _bars(age_rows, count))
    ranges = ""
    if groups:
        predicted = salary.get("prediction_counts", {}).get("predicted", 0)
        ranges = _panel("Salary evidence", "Middle 50% of listed pay",
                        f"Each posting contributes its midpoint or only known bound. Adzuna flagged {predicted} "
                        "pay estimates across the full sample. Verify terms with employers.",
                        "".join(_pay_range(group) for group in groups))
        ranges = f'<div class="salary">{ranges}</div>'
    return (f'{_STYLE}<div class="scout-snapshot">{header}'
            f'<div class="grid">{title_panel}{skill_panel}{pay_panel}</div>'
            f'<div class="grid pair">{employer_panel}{age_panel}</div>{ranges}</div>')


def _search_evidence(result):
    """Use recorded calls for actual search parameters, never infer them from preferences."""
    calls, excluded = [], {}
    rejected = set(result.get("irrelevant_posting_ids", []))
    for message in result.get("messages", []):
        for call in getattr(message, "tool_calls", []):
            if call.get("name") == "search_adzuna_jobs":
                args = call["args"]
                calls.append({"Query": args.get("query"), "Location": args.get("location"),
                              "Country": args.get("country_code"), "Days": args.get("max_days_old", 30),
                              "Page": args.get("page", 1)})
        if not rejected or not isinstance(message, ToolMessage):
            continue
        try:
            payload = json.loads(message.content)
        except (ValueError, TypeError):
            continue
        if isinstance(payload, dict):
            for row in payload.get("results") or []:
                if isinstance(row, dict) and row.get("posting_id") in rejected:
                    excluded[row["posting_id"]] = row
    return calls, [excluded.get(key, {"posting_id": key}) for key in sorted(rejected)]


def _postings(rows):
    st.dataframe(
        [{"Posting ID": row["posting_id"], "Title": row.get("title"),
          "Location": row.get("location"), "Source": row.get("source_url")} for row in rows],
        hide_index=True,
        column_config={"Source": st.column_config.LinkColumn("Source", display_text="Open listing")},
    )


def render_recruiter_snapshot(brief: MarketBrief, result: dict) -> None:
    st.html(_dashboard(brief, result))
    sources = result.get("posting_sources", [])
    calls, excluded = _search_evidence(result)
    with st.expander("Search details and title matches"):
        if calls:
            st.caption("Recorded Adzuna search requests")
            st.dataframe(calls, hide_index=True)
        else:
            st.caption("Search history unavailable for this run.")
        request = result.get("request")
        if request:
            st.text(f"Preferences only · Seniority {request.seniority or 'any'} · "
                    f"Work mode {request.work_mode or 'any'} · Currency {request.currency or 'any'}")
            st.caption("These preferences can guide planning. Adzuna applies no separate filters for them. "
                       "Salary values stay in their original currency.")
        if sources:
            titles = sorted({row["title"] for row in sources})
            selected = st.multiselect("Compare matching titles", titles, placeholder="All matching titles")
            matches = [row for row in sources if not selected or row["title"] in selected]
            st.caption(f"Showing {len(matches)} of {len(sources)} matching postings. "
                       "This selection affects only the list below.")
            _postings(matches)
        if excluded:
            st.caption(f"{len(excluded)} excluded by title")
            _postings(excluded)
    if brief.insights or brief.skill_evidence:
        with st.expander("Findings, confidence and source links"):
            for insight in brief.insights:
                st.text(insight.finding)
                st.caption(f"{insight.confidence} confidence · {insight.postings_behind} cited postings")
                if insight.confidence_basis:
                    st.text(insight.confidence_basis)
                if insight.caveat:
                    st.text(insight.caveat)
                ids = set(insight.evidence)
                evidence = [row for row in sources if row["posting_id"] in ids]
                if evidence:
                    _postings(evidence)
            if brief.skill_evidence:
                skills = {item.skill: item for item in brief.skill_evidence}
                selected = st.selectbox("Inspect skill evidence", list(skills))
                ids = set(skills[selected].evidence)
                _postings([row for row in sources if row["posting_id"] in ids])
