# Talent Market Scout design notes

## Architecture and state

Scout turns a hiring request into a brief a recruiter can check against individual job postings.

**Intake → clarify if needed → review plan → search → filter → analyze → write brief**

I used a LangGraph `StateGraph` because clarification and search can both loop. Explicit routing lets each loop stop independently. If too few titles match, Scout can broaden the search twice, with six Adzuna calls allowed across the run.

The typed `ScoutState` keeps the request, clarification history, plan, tool messages, postings, retry counts, warnings and final brief together. The model chooses queries and extracts skills in parallel batches of up to 100 postings. Python deduplicates by posting ID and computes counts, percentages and salary statistics. This split makes the numbers reproducible from the extracted evidence. Pydantic validates the brief before export.

## Human review and resume

[Data Analyst, Bangalore](../samples/clear_request.md) goes straight to plan review. For [Engineer, Texas](../samples/ambiguous_request.md), Scout first asks which discipline and whether to search statewide or in a city. The answers narrow the request to Software Engineer in Austin.

Both paths pause before fetching listings so the recruiter can edit the titles, location, country and date window. LangGraph’s `interrupt()` pauses execution. An in-memory checkpointer saves progress under a thread ID. Streamlit sends `Command(resume=...)` with that same ID, so the reviewer can continue without restarting intake.

## Failure modes

- **Geography.** Adzuna can return nearby towns. Only 14 of 40 Austin-area matches listed Austin itself. A city-only recruiter would overestimate local activity.
- **Compensation.** All 40 Austin-area postings included pay, but only two specified a period. One was hourly and one annual. Neither group met the five-posting minimum for a range.
- **Skills.** Short descriptions can omit requirements. If the model skips or repeats a posting ID, Scout excludes the batch. Skill percentages then describe only the remaining postings.

## What I’d build next

I’d add a city-only option and show how many postings it excludes. Next, I’d compare title matches and extracted skills against recruiter-reviewed examples, then add per-user database checkpoints so a server restart cannot erase a pending review.
