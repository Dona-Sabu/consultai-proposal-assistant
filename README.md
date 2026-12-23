# consultai-proposal-assistant

Multi-agent proposal drafting assistant with RAG and an MCP server. Uses synthetic data only.

A consultant types a client request. The assistant finds similar past projects, drafts a proposal that cites them, checks its own draft, and saves it.

![How a client request becomes a cited proposal draft](docs/architecture.svg)

## How it works, in plain words

Think of a small consulting team where each member does one job, and a librarian who finds the right files.

1. **Analyst** reads the request and lists what the client needs. If the request is too vague (for example "make us digital"), it asks questions and stops. It does not guess.
2. **Research** searches the library of past projects by *meaning*, not by exact words, and fetches the rate card.
3. **Writer** drafts the proposal. Every past project it mentions must carry a source tag such as `[cs-001]`.
4. **Reviewer** checks the draft. If it finds problems, the Writer gets **one** rewrite. After that the draft is saved either way, and any unresolved problems are printed at the bottom, so nothing is hidden.
5. **Save** stores the draft and shows it with its sources and a verdict: *Approved* or *Needs review*.

### How the model is used

- The **language model** is used in three steps only: Analyst (read), Writer (write) and Reviewer (check). Research and Save are plain code.
- **The order of the steps is fixed by the code** (a LangGraph flowchart). The model does not decide which step runs next or which tool to call.
- The model is a **setting**, not part of the code. In `.env`, `CONSULTAI_PROVIDER` picks any server that speaks the OpenAI chat format, or the Claude API. Nothing else changes.
- A model can make mistakes, so the Reviewer also runs **plain code checks** that a weak model cannot skip:
  - it cites at least one past project;
  - every cited source was really found by the search;
  - a retired service is never offered;
  - a failed project is used only as a lesson, never as a success;
  - if nothing matched, the draft says "No similar past project found".

### The toolbox (MCP server)

The steps do not read files themselves. They ask an [MCP](https://modelcontextprotocol.io) server, which offers three tools:

| Tool | What it does |
|---|---|
| `search_case_studies` | Finds similar past projects by meaning. Matches below a score of 0.30 are dropped. |
| `get_rate_card` | Returns daily rates per role plus the discount and contingency rules. |
| `save_draft` | Writes the finished proposal to a file, with a safe file name. |

Because MCP is a standard, any MCP-capable app could use these tools, not only this one. A test starts the server as a separate process and calls it that way.

### The library of past projects

15 made-up documents in `data/case_studies/`: 11 case studies (including one failed, one partial and one late project), 2 service notes (one is retired), a rate card and a lessons-learned note. They are cut into 23 pieces and stored in a Chroma vector index. The index rebuilds itself when a document is added, removed or edited.

**All data in this repository is synthetic.** Company names, numbers and rates are invented for this demo.

## Run it

Needs Python 3.11 or newer. The first search downloads a small embedding model (about 80 MB), so it needs internet once.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env        # only needed when you use a real model
```

```bash
streamlit run ui/app.py                 # the screen (starts in demo mode)
uvicorn consultai.api:app --reload      # the REST API: POST /draft, GET /health
python -m consultai.mcp_server          # the MCP server on its own (stdio)
pytest                                  # all tests
```

### Demo mode

The screen starts in **demo mode**, which uses a stand-in instead of a real model. It returns fixed sample text, labelled "DEMO MODE", so you can see the screen, the steps and the Reviewer at work. **It is not a real proposal.** To use a real model, set `CONSULTAI_PROVIDER`, `CONSULTAI_MODEL` and the related settings in `.env`, then turn demo mode off in the sidebar.

## Tests and evaluation

- The test suite covers the search, the MCP tools (called through a real MCP client), the agent flow, the REST API, the screen and the scorer. Agent tests use a scripted fake model, so they need no network, key or cost.
- `eval/requests.json` holds 13 sample requests: 11 with a known right project, one with no matching project, and one vague. Two are traps: one failed project that must only be used as a lesson, and one retired service that must not be offered.
- `python -m consultai.evaluation` scores each draft against a checklist, with the Reviewer's rewrite step off and on, so you can see whether it helps.

### Results

**No real-model results yet.** The scores from `--demo` come from fixed text and say nothing about quality, so they are not reported here. This table will be filled in after a run with a real model.

| Model | Rewrite off | Rewrite on |
|---|---|---|
| (not run yet) | | |

## What is not built yet

- A Dockerfile and compose file.
- A real-model evaluation run (see above).
- Queue and background worker, a database for draft history, login and roles, tracing and cost tracking.
- The model does not choose tools itself. The Research step always runs the same searches. A mode where the Writer asks for extra searches is a possible next step.
- The rate card is dated 2025 and is not checked for expiry.

## Project layout

```
src/consultai/   agents, MCP server, tools, search, model layer, API, evaluation
ui/              Streamlit screen
data/            the synthetic documents
eval/            sample requests for the scorer
tests/           unit, API, UI and MCP tests
docs/            the diagram
```
