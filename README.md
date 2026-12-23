# consultai-proposal-assistant

Multi-agent proposal drafting assistant with RAG and an MCP server. Uses synthetic data only.

A client request goes through five steps and produces a draft proposal that cites the past projects it relied on.

![How a client request becomes a cited proposal draft](docs/architecture.svg)

## How it works

Three of the five steps call a language model. The other two are deterministic code.

1. **Analyst** extracts the client's requirements from the request. If the request is too vague (for example "make us digital"), it returns clarifying questions and the run stops.
2. **Research** runs a semantic search over past projects and retrieves the rate card.
3. **Writer** drafts the proposal. Each past project it mentions must be cited by identifier, for example `[cs-001]`.
4. **Reviewer** checks the draft against the requirements and a set of rules. If it finds issues, the Writer gets one rewrite. The draft is then saved either way, and any unresolved issues are appended to it.
5. **Save** stores the draft and returns it with its sources and a verdict: approved or needs review.

### How the model is used

- The **language model** is used in three steps only: Analyst (read), Writer (write) and Reviewer (check). Research and Save are plain code.
- **The order of the steps is fixed by the code** (a LangGraph flowchart). The model does not decide which step runs next or which tool to call.
- The model is a **setting**, not part of the code. In `.env`, `CONSULTAI_PROVIDER` picks any server that speaks the OpenAI chat format, or the Claude API. Nothing else changes.
- Model output can be wrong, so the Reviewer also runs **deterministic checks** that do not depend on output quality:
  - it cites at least one past project;
  - every cited source appears in the search results;
  - a deprecated service is never offered;
  - a failed project is used only as a lesson, never as a success;
  - if nothing matched, the draft says "No similar past project found";
  - if the rate card is expired or not yet valid, any rates quoted are marked as indicative only.

### MCP server

The steps do not read files directly. They call an [MCP](https://modelcontextprotocol.io) server that exposes three tools:

| Tool | What it does |
|---|---|
| `search_case_studies` | Finds similar past projects by meaning. Matches below a score of 0.30 are dropped. |
| `get_rate_card` | Returns daily rates per role plus the discount and contingency rules. |
| `save_draft` | Writes the finished proposal to a file, with a safe file name. |

Because MCP is a standard protocol, any MCP-capable client can use these tools. A test starts the server as a separate process and calls it through an MCP client.

### Rate card validity

The rate card header carries `valid_from` and `valid_until` dates, which are the only place the validity period is stated. `get_rate_card` compares them with today's date and returns `status` as `current`, `expired` or `not_yet_valid`, with a warning when it is not current. The Writer is instructed to describe such rates as indicative only, and the Reviewer flags a draft that quotes them without saying so.

### Knowledge base

15 synthetic documents in `data/case_studies/`: 11 case studies (including one failed, one partial and one late project), 2 service notes (one is retired), a rate card and a lessons-learned note. They are split into 23 chunks and stored in a Chroma vector index. The index rebuilds itself when a document is added, removed or edited.

**All data in this repository is synthetic.** Company names, numbers and rates are invented for this demo.

## Run it

Needs Python 3.11 or newer. The first search downloads a small embedding model (about 80 MB), so it needs internet once.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env        # only needed when you use a real model
```

### Docker

```bash
docker compose up --build
```

The API is served at `http://localhost:8000` (interactive docs at `/docs`) and the interface at `http://localhost:8501`. The image includes the search index and the embedding model, so it does not need internet access at run time. It runs as an unprivileged user and starts in demo mode.

### Local

```bash
streamlit run ui/app.py                 # the interface (starts in demo mode)
uvicorn consultai.api:app --reload      # the REST API: POST /draft, GET /health
python -m consultai.mcp_server          # the MCP server on its own (stdio)
pytest                                  # all tests
```

### Demo mode

The interface and the API start in **demo mode** (`CONSULTAI_PROVIDER=demo`, the default), which uses a stand-in instead of a real model. It returns fixed sample text, labelled "DEMO MODE", to demonstrate the interface, the pipeline steps and the Reviewer. Its output is not a real proposal. To use a real model, copy `.env.example` to `.env` and set `CONSULTAI_PROVIDER` (`openai_compat` or `anthropic`), `CONSULTAI_MODEL` and the related variables. The interface then starts with demo mode off.

## Tests and evaluation

- The test suite covers the search, the MCP tools (called through a real MCP client), the agent flow, the REST API, the screen and the scorer. Agent tests use a scripted fake model, so they need no network, key or cost.
- `eval/requests.json` holds 13 sample requests: 11 with a known right project, one with no matching project, and one vague. Two are traps: one failed project that must only be used as a lesson, and one retired service that must not be offered.
- `python -m consultai.evaluation` scores each draft against a checklist, with the Reviewer's rewrite step off and on, so you can see whether it helps.

### Results

**No real-model results yet.** The scores from `--demo` come from fixed text and say nothing about quality, so they are not reported here. This table will be filled in after a run with a real model.

| Model | Rewrite off | Rewrite on |
|---|---|---|
| (not run yet) | | |

## Limitations and planned work

- A real-model evaluation run (see above).
- Queue and background worker, a database for draft history, login and roles, tracing and cost tracking.
- The model does not choose tools itself. The Research step always runs the same searches. A mode where the Writer asks for extra searches is a possible next step.
- The container is tested in demo mode only.

## Project layout

```
src/consultai/   agents, MCP server, tools, search, model layer, API, evaluation
ui/              Streamlit interface
data/            synthetic documents
eval/            evaluation requests
tests/           unit, API, UI and MCP tests
docs/            architecture diagram
```
