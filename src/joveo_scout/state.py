from __future__ import annotations

from typing import Annotated, Any, TypedDict
import operator

from langgraph.graph import MessagesState

from joveo_scout.schemas import HiringRequest, JobPosting, MarketBrief, SearchPlan


class ScoutState(MessagesState, total=False):
    request: HiringRequest
    clarification_questions: list[str]
    clarification_answers: dict[str, str]
    asked_questions: list[str]
    received_answers: list[str]
    clarification_rounds: int
    active_provider: str | None
    search_degraded: bool
    compact_search: bool
    search_plan: SearchPlan
    postings: list[JobPosting]
    skill_batches: list[list[dict[str, str]]]
    skill_batch_results: Annotated[list[dict[str, Any]], operator.add]
    irrelevant_posting_ids: list[str]
    search_attempt: int
    search_tool_calls: int
    warnings: list[str]
    analysis: dict[str, Any]
    brief: MarketBrief
    output_markdown: str
    posting_sources: list[dict[str, Any]]
    error: str
