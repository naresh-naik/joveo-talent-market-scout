from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, field_serializer, field_validator


class HiringRequest(BaseModel):
    role: str = ""
    location: str = ""
    seniority: str | None = None
    work_mode: Literal["remote", "hybrid", "onsite"] | None = None
    currency: str | None = None
    country_code: str = Field(default="in", min_length=2, max_length=2)
    target_postings: int = Field(default=100, ge=1, le=500)
    posted_within_days: int = Field(default=30, ge=1, le=365)


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=8)
    location_query: str
    country_code: str
    posted_within_days: int = Field(ge=1, le=365)
    rationale: str


class JobPosting(BaseModel):
    posting_id: str
    title: str
    company: str | None = None
    location: str
    description: str = ""
    source_url: HttpUrl | None = None
    posted_at: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: str | None = None
    salary_is_estimated: bool | None = None

    @field_serializer("source_url")
    def serialize_source_url(self, value: HttpUrl | None) -> str | None:
        return str(value) if value is not None else None


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list)


class SkillBatch(BaseModel):
    postings: list[PostingSkills]


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    evidence_consistency: Literal["consistent", "mixed", "limited"] = "limited"
    confidence_basis: str = ""
    postings_behind: int = Field(ge=0)
    evidence: list[str] = Field(default_factory=list)
    caveat: str | None = None


class SkillEvidence(BaseModel):
    skill: str
    postings_mentioning: int = Field(ge=0)
    postings_in_skill_analysis: int = Field(ge=0)
    share_percent: float = Field(ge=0, le=100)
    evidence: list[str] = Field(default_factory=list)


class EmployerCount(BaseModel):
    employer: str
    postings: int = Field(ge=0)


class MarketBrief(BaseModel):
    summary: str = Field(min_length=1)
    insights: list[Insight]
    recommended_title: str
    salary_band: str
    salary_basis: str
    top_skills: list[str]
    skill_evidence: list[SkillEvidence] = Field(default_factory=list)
    skills_analyzed_postings: int = Field(default=0, ge=0)
    employer_counts: list[EmployerCount] = Field(default_factory=list)
    recency_as_of_utc_date: str | None = None
    recency_counts: dict[str, int] = Field(default_factory=dict)
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_confidence: Literal["High", "Medium", "Low"] = "Low"
    hiring_outlook_reason: str
    questions_asked: list[str] = Field(default_factory=list)
    answers_received: list[str] = Field(default_factory=list)
    postings_analysed: int = Field(ge=0)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("summary")
    @classmethod
    def summary_must_have_two_or_three_sentences(cls, value: str) -> str:
        sentences = [part for part in re.split(r"(?<=[.!?])\s+", value.strip()) if part]
        if not 2 <= len(sentences) <= 3:
            raise ValueError("summary must contain 2 or 3 sentences")
        return value.strip()

    @field_validator("hiring_outlook_reason")
    @classmethod
    def outlook_reason_must_be_one_sentence(cls, value: str) -> str:
        if "\n" in value or "\r" in value:
            raise ValueError("hiring_outlook_reason must be one line")
        sentences = [part for part in re.split(r"(?<=[.!?])\s+", value.strip()) if part]
        if len(sentences) != 1:
            raise ValueError("hiring_outlook_reason must contain exactly one sentence")
        return value.strip()
