import json

import httpx

from joveo_scout.jobs import _explicit_salary_period, search_adzuna_jobs


def call_tool():
    return search_adzuna_jobs.invoke(
        {
            "query": "data analyst",
            "location": "Bangalore",
            "country_code": "in",
        }
    )


def test_missing_credentials_returns_actionable_error(monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)

    payload = json.loads(call_tool())

    assert payload["results"] == []
    assert "credentials are missing" in payload["error"]


def test_explicit_salary_period_is_extracted_only_when_unambiguous():
    assert _explicit_salary_period("Compensation: INR 12 LPA") == "year"
    assert _explicit_salary_period("Pay is $40 per hour") == "hour"
    assert _explicit_salary_period("Competitive salary; paid monthly and annually") is None
    assert _explicit_salary_period("Salary depends on experience") is None


def test_success_maps_local_currency_and_prediction_flag(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "count": 1,
                "results": [
                    {
                        "id": 123,
                        "title": "Data Analyst",
                        "company": {"display_name": "Example Co"},
                        "location": {"display_name": "Bangalore, Karnataka"},
                        "description": "SQL and reporting",
                        "redirect_url": "https://www.adzuna.in/jobs/123",
                        "created": "2026-12-01T10:00:00Z",
                        "salary_min": 1000000,
                        "salary_max": 1500000,
                        "salary_is_predicted": "0",
                    }
                ],
            }

    monkeypatch.setattr("joveo_scout.jobs.httpx.get", lambda *args, **kwargs: Response())
    payload = json.loads(call_tool())
    posting = payload["results"][0]

    assert payload["total_estimate"] == 1
    assert posting["posting_id"] == "123"
    assert posting["source_url"] == "https://www.adzuna.in/jobs/123"
    assert posting["salary_currency"] == "INR"
    assert posting["salary_period"] is None
    assert posting["salary_is_estimated"] is False


def test_rate_limit_is_returned_as_a_warning(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")

    class Response:
        status_code = 429

    monkeypatch.setattr("joveo_scout.jobs.httpx.get", lambda *args, **kwargs: Response())
    payload = json.loads(call_tool())

    assert payload["results"] == []
    assert payload["error"] == "Adzuna rate limit reached."


def test_timeout_does_not_leak_request_details(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")

    def timeout(*args, **kwargs):
        raise httpx.TimeoutException("private request details")

    monkeypatch.setattr("joveo_scout.jobs.httpx.get", timeout)
    payload = json.loads(call_tool())

    assert payload["results"] == []
    assert payload["error"] == "Adzuna request timed out."
    assert "private request details" not in payload["error"]


def test_http_error_is_sanitized(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    response = httpx.Response(
        503,
        request=httpx.Request("GET", "https://api.adzuna.com/private-query"),
    )
    monkeypatch.setattr("joveo_scout.jobs.httpx.get", lambda *args, **kwargs: response)

    payload = json.loads(call_tool())

    assert payload["results"] == []
    assert payload["error"] == "Adzuna returned HTTP 503."
    assert "private-query" not in payload["error"]
