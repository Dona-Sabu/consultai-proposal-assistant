"""REST API:  POST /draft  turns a client request into a proposal draft.

Run it:  uvicorn consultai.api:app --reload
"""
from __future__ import annotations

import time

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from consultai.agents import ToolError, run
from consultai.llm import LLM, PROVIDER_ERRORS, get_llm

app = FastAPI(title="ConsultAI proposal assistant", version="0.1.0")


class DraftRequest(BaseModel):
    request: str = Field(min_length=10, max_length=4000, description="The client request, as free text")


class Source(BaseModel):
    doc_id: str
    title: str
    status: str
    score: float


class DraftResponse(BaseModel):
    status: str  # needs_clarification | approved | needs_review
    questions: list[str] = []
    requirements: list[str] = []
    draft: str | None = None
    sources: list[Source] = []
    issues: list[str] = []
    saved_file: str | None = None
    seconds: float


def model() -> LLM:
    try:
        return get_llm()
    except RuntimeError as err:  # e.g. provider needs a key that is not set
        raise HTTPException(status_code=503, detail=str(err)) from err


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


@app.post("/draft", response_model=DraftResponse)
async def draft(body: DraftRequest, llm: LLM = Depends(model)) -> DraftResponse:
    started = time.perf_counter()
    try:
        state = await run(body.request, llm)
    except PROVIDER_ERRORS as err:
        raise HTTPException(status_code=502, detail=f"Could not reach the model: {type(err).__name__}: {err}") from err
    except ToolError as err:  # a tool failed (for example the drafts folder is not writable)
        raise HTTPException(status_code=500, detail=str(err)) from err
    except ValueError as err:  # the model's reply could not be read
        raise HTTPException(status_code=502, detail=f"Model gave an unreadable reply: {err}") from err
    seconds = round(time.perf_counter() - started, 2)

    if state["vague"]:
        return DraftResponse(status="needs_clarification", questions=state["questions"], seconds=seconds)
    return DraftResponse(
        status="approved" if state["approved"] else "needs_review",
        requirements=state["requirements"],
        draft=state["draft"],
        sources=[Source(**{k: m[k] for k in ("doc_id", "title", "status", "score")}) for m in state["matches"]],
        issues=state["issues"],
        saved_file=state["saved_file"],
        seconds=seconds,
    )
