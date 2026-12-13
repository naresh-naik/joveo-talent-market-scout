from __future__ import annotations

import json
import os
import re

import httpx
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field


COUNTRY_CURRENCY = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD",
    "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP",
    "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD",
    "pl": "PLN", "sg": "SGD", "us": "USD", "za": "ZAR",
}


def _salary_prediction_flag(value: object) -> bool | None:
    if value in (1, "1", True):
        return True
    if value in (0, "0", False):
        return False
    return None


def _explicit_salary_period(description: str) -> str | None:
    """Infer period only from unambiguous pay-period language in the posting text."""
    patterns = {
        "year": r"\b(?:per\s+annum|per\s+year|annually|annual(?:ly)?|yearly|p\.a\.|lpa)\b|/\s*(?:yr|year)\b",
        "month": r"\b(?:per\s+month|monthly|per\s+month)\b|/\s*(?:mo|month)\b",
        "week": r"\b(?:per\s+week|weekly)\b|/\s*(?:wk|week)\b",
        "day": r"\b(?:per\s+day|daily)\b|/\s*(?:day|day)\b",
        "hour": r"\b(?:per\s+hour|hourly)\b|/\s*(?:hr|hour)\b",
    }
    found = {period for period, pattern in patterns.items() if re.search(pattern, description, re.I)}
    return next(iter(found)) if len(found) == 1 else None


class AdzunaSearchInput(BaseModel):
    query: str = Field(description="Job title or concise role keywords.")
    location: str = Field(description="City, region, or country to search.")
    country_code: str = Field(description="Two-letter Adzuna country code, such as in or us.")
    page: int = Field(default=1, ge=1, le=10)
    page_size: int = Field(default=50, ge=1, le=50)
    max_days_old: int = Field(default=30, ge=1, le=365)


@tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
def search_adzuna_jobs(
    query: str,
    location: str,
    country_code: str,
    page: int = 1,
    page_size: int = 50,
    max_days_old: int = 30,
) -> str:
    """Search real job advertisements in Adzuna and return postings with source URLs."""
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return json.dumps({"error": "Adzuna credentials are missing from the local .env file.", "results": []})
    country = country_code.strip().lower()
    if len(country) != 2 or not country.isalpha():
        return json.dumps({"error": "country_code must be a two-letter country code.", "results": []})

    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": min(page_size, 50),
        "what": query,
        "where": location,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    try:
        response = httpx.get(url, params=params, timeout=20.0)
        if response.status_code == 429:
            return json.dumps({"error": "Adzuna rate limit reached.", "results": []})
        response.raise_for_status()
        payload = response.json()
    except httpx.TimeoutException:
        return json.dumps({"error": "Adzuna request timed out.", "results": []})
    except httpx.HTTPStatusError as exc:
        return json.dumps({"error": f"Adzuna returned HTTP {exc.response.status_code}.", "results": []})
    except (httpx.HTTPError, ValueError):
        return json.dumps(
            {"error": "Adzuna response could not be read because of a network or data error.", "results": []}
        )

    results = []
    for item in payload.get("results", []):
        location_data = item.get("location") or {}
        company_data = item.get("company") or {}
        results.append(
            {
                "posting_id": str(item.get("id", "")),
                "title": item.get("title") or "",
                "company": company_data.get("display_name"),
                "location": location_data.get("display_name") or location,
                "description": item.get("description") or "",
                "source_url": item.get("redirect_url"),
                "posted_at": item.get("created"),
                "salary_min": item.get("salary_min"),
                "salary_max": item.get("salary_max"),
                "salary_currency": COUNTRY_CURRENCY.get(country),
                "salary_period": _explicit_salary_period(item.get("description") or ""),
                "salary_is_estimated": _salary_prediction_flag(item.get("salary_is_predicted")),
            }
        )
    return json.dumps({"total_estimate": payload.get("count"), "results": results}, ensure_ascii=False)


def get_search_tool() -> BaseTool:
    return search_adzuna_jobs
