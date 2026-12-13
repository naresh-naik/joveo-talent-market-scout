# Joveo Talent Market Scout

[Open the live app](https://joveo-talent-market-scout.streamlit.app/) · [Watch the demo (2:22)](https://drive.google.com/file/d/1Z32f50RdssRQpqByDIk6QpHCqnesIMCL/view) · [View a full search (0:47)](https://drive.google.com/file/d/1gb6NiCLIQRdQeWyjtlm6v7Ci8gLkZaJc/view)

Talent Market Scout searches Adzuna job postings to show which employers are hiring, which skills they mention and whether there’s enough salary data to recommend a pay range.

## How it works

1. Enter a role, location and country code. The agent asks follow-up questions if needed.
2. Review and approve the job titles, location and date range before the search starts.
3. Read the recruiter snapshot and market brief, check the source postings, or download the results as Markdown or JSON.

## Sample runs

| Request | Clarification | Brief |
| --- | --- | --- |
| Data Analyst, Bangalore | None | [Markdown](samples/clear_request.md) · [JSON](samples/clear_request.json) |
| Engineer, Texas | Which discipline and city? Software Engineer, Austin. | [Markdown](samples/ambiguous_request.md) · [JSON](samples/ambiguous_request.json) |

## Run locally

Use Python 3.12 on macOS or Linux.

```sh
git clone https://github.com/naresh-naik/joveo-talent-market-scout.git
cd joveo-talent-market-scout
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp .env.example .env
```

For live searches, set `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` and at least one of `GEMINI_API_KEY`, `OPENAI_API_KEY` or `GROK_API_KEY` in `.env`. Sample runs work without keys.

```sh
python -m streamlit run streamlit_app.py
```

## Limitations

- Adzuna covers part of the market. Posting counts alone can’t predict hiring difficulty.
- Seniority, work mode and currency are preferences. They don’t filter the Adzuna search.
- A pay range requires at least five postings with the same currency and pay period.
- Incomplete descriptions or model failures can leave gaps in skill counts. Check the report warnings.

[One-page write-up on LangGraph, human review, failure modes and next steps](docs/architecture_and_limitations.md)
