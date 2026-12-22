# consultai-proposal-assistant

Multi-agent proposal drafting assistant with RAG and an MCP server. Uses synthetic data only.

**Status:** work in progress. A client request goes in, and a draft proposal with cited sources comes out.

## Planned design
- RAG: Chroma search over synthetic case studies
- MCP server: `search_case_studies`, `get_rate_card`, `save_draft`
- Agents (LangGraph): Analyst, Writer, Reviewer
- API: FastAPI `POST /draft`
- UI: Streamlit
- Docker: one command to run

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your own API key
```

## Data
All data in this repo is synthetic and made up for this demo.
