# Joveo Talent Market Scout

Talent Market Scout turns a hiring request into a recruiter snapshot, a market brief and a table of linked job postings. It uses Streamlit for the interface, LangGraph for orchestration, a LangChain tool for Adzuna search and Pydantic for structured outputs.

[Read the one-page design notes](docs/architecture_and_limitations.md) for the graph, human review, failure modes and next steps.

## Explore two completed runs

You can review the saved results without credentials. Each Markdown brief includes run notes and source links. Each JSON file includes the initial and resolved requests, questions, answers, structured brief and posting records.

| Initial request | Clarification | Final brief |
| --- | --- | --- |
| Data Analyst, Bangalore (in) | No clarification needed | [Markdown](samples/clear_request.md) · [JSON](samples/clear_request.json) |
| Engineer, Texas (us) | The agent asked for the engineering discipline and search area. The answers were Software Engineer and Austin. | [Markdown](samples/ambiguous_request.md) · [JSON](samples/ambiguous_request.json) |

Both examples used a 30-day window and a target of 25 matches. Search results arrive in batches, so the final count can exceed the target. For both runs the search plan was approved with the resolved role as the title query. The Austin search includes nearby communities in Travis County. The samples retain the recorded clarification exchange and omit tracking parameters from Adzuna links. The Austin summary was edited for clarity. Listings and model responses change over time.

## Set up locally

Use Python 3.12 and Git. Run these commands in a terminal on macOS or Linux.

```sh
git clone https://github.com/naresh-naik/joveo-talent-market-scout.git
cd joveo-talent-market-scout
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp .env.example .env
```

On Windows, create the environment with `py -3.12 -m venv .venv`, activate it with `.\.venv\Scripts\Activate.ps1` and use `Copy-Item .env.example .env` in PowerShell.

Open the local `.env` file. Set `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` using an [Adzuna developer account](https://developer.adzuna.com/). Set `AI_PROVIDER` to the preferred provider and supply at least one model key. Leave unwanted providers blank.

| AI_PROVIDER | Required key | Model setting |
| --- | --- | --- |
| openai | OPENAI_API_KEY | OPENAI_MODEL |
| gemini | GEMINI_API_KEY | GEMINI_MODEL |
| grok | GROK_API_KEY | GROK_MODEL |

Choose a model available to your account that supports tool calls and structured output. The live workflow calls external services and can consume credits. Keep credentials in your local environment. Never commit `.env`.

## Automatic model failover

Scout defaults to **Gemini → OpenAI → Grok**. An explicit `AI_PROVIDER` moves that provider to the front. Missing keys are skipped. Only configure providers allowed to process your hiring requests and posting data. Each service can charge for requests. A configured key does not guarantee available credit.

Planning, tool selection, skill extraction and brief writing each try the configured models in turn on errors or invalid responses. Each attempt uses a 60-second request timeout. The next step starts with the provider that recovered the run. A new request starts with the configured primary. The workflow keeps its thread, approved plan and collected evidence.

If all models fail, Scout offers the original request for approval. If search decisions fail, it uses the first approved query once or retains the listings already fetched. Failed skill batches are excluded and the brief can fall back to the available evidence. Adzuna is the sole jobs source, so switching language models cannot restore an unavailable jobs API.

## Streamlit Community Cloud

Select this repository, branch `main`, entry point `streamlit_app.py` and Python 3.12. The root `requirements.txt` installs the local package and dependencies. The app opens on **New research**. Live submission requires credentials. Select **Sample runs** to explore and download either completed report without provider calls.

For live searches on a restricted deployment, use the app’s Secrets settings for the primary, any backup providers and Adzuna variables from `.env.example`. Use top-level TOML strings. Anyone who can run searches can consume the configured accounts’ quotas.

## Run a search

```sh
python -m streamlit run streamlit_app.py
```

1. Open [localhost:8501](http://localhost:8501). Enter a role, location and matching two-letter Adzuna country code. Select **Start market research**.
2. A specific request goes straight to the plan. For a vague request, answer the questions and choose **Resume research**. The checkpointer resumes the same thread.
3. Review the title variants, geography and date window. Choose **Approve plan and fetch postings**. Both paths require this review before job retrieval.
4. Read the **Recruiter snapshot**, inspect the **Market brief** and follow sources in **Evidence postings**. Download Markdown for a readable report or JSON for the brief and posting records.

## How the workflow works

The graph assesses the request, pauses if necessary, then generates a search plan for approval. The search agent can make up to six tool calls and broaden the search up to twice when the sample is small. It deduplicates by posting ID and filters titles for relevance. The analysis stage computes employer counts, posting age and pay coverage. It extracts skills in batches of up to 100 postings, then combines the results by posting ID. The final step validates the brief and renders the exports.

## Known limitations

- [Adzuna](https://developer.adzuna.com/docs/search) covers part of the market. Links may expire. A posting count does not measure vacancies, candidate supply or time to hire. Treat the low-confidence hiring outlook as a placeholder.
- Title matching can miss synonyms or include adjacent roles. Search broadening can include nearby locations. Seniority, work mode and currency are preferences without dedicated API filters. Salary values are never converted.
- Posting descriptions can be truncated. Skill extraction can miss requirements or separate synonyms. Confidence depends on the number and consistency of cited postings. Fewer than 20 citations caps confidence at Low, and fewer than 50 caps it at Medium.
- A pay benchmark requires at least five postings with the same currency and explicit pay period. Figures use listed midpoints or the sole available bound and may include predicted pay. Verify compensation with employers.
- Provider errors, rate limits or incomplete responses can leave partial results. Check warnings, evidence counts and run notes before making decisions.
- This is a single-user local app. Checkpoints and preferences live in memory and reset on restart. Search terms go to Adzuna. Configured model providers may process the hiring request and posting data during failover.

## Run the tests

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
```

The offline tests cover clarification, plan review, search failures, relevance, skill counts, salary thresholds, the snapshot and both export formats. They run without live credentials.
