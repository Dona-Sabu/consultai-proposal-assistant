"""Streamlit interface:  streamlit run ui/app.py"""
import asyncio
import time

import pandas as pd
import streamlit as st

from consultai import agents, tools
from consultai.agents import REVIEW_RULES
from consultai.demo_llm import DemoLLM
from consultai.llm import active_model, get_llm, provider_name
from consultai.presentation import describe_step, review_rows, sources_rows, trace_rows, verdict

st.set_page_config(page_title="ConsultAI proposal assistant", page_icon=None, layout="wide")

EXAMPLES = {
    "Bank reports to the cloud": "We want to move our bank's monthly regulatory reports to the cloud. We have about 40 reports and a strict data-residency rule.",
    "Insurance claims intake": "Our insurance company gets thousands of motor claims by email and staff retype everything. We want to speed up first response.",
    "Past failure as a lesson": "A home goods retailer wants to replace its online shop with a new commerce platform in six months, before the holiday season.",
    "Vague request": "make us digital",
    "No matching project": "design a rocket engine for a satellite launch",
}
STEP_TITLES = {"analyst": "Analyst", "research": "Research", "writer": "Writer", "reviewer": "Reviewer", "finish": "Save"}
RESULT_COLOURS = {"Passed": "#2E7D4F", "Failed": "#B3402F"}


def show_table(frame: pd.DataFrame) -> None:
    """A plain table (it renders inside hidden tabs, unlike the canvas grid), with Failed results highlighted."""
    frame = frame.copy()
    for column in ("Time (s)", "Score"):
        if column in frame:
            frame[column] = frame[column].map(lambda value: f"{value:.2f}")
    if "Result" in frame:
        frame = frame.style.map(lambda value: f"color: {RESULT_COLOURS.get(value, 'inherit')}; font-weight: 600", subset=["Result"])
    st.table(frame, hide_index=True)


def knowledge_base_size() -> int:
    return len(list(tools.DATA_DIR.glob("*.md")))


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ConsultAI")
    st.caption("Proposal drafting assistant")
    demo = st.toggle("Demo mode", value=provider_name() == "demo",
                     help="Uses fixed sample text instead of a language model. Turn off to use the model set by CONSULTAI_PROVIDER in .env.")
    st.markdown("**Model**  \n" + ("demo stand-in" if demo else (active_model() or "not set (set CONSULTAI_MODEL in .env)")))
    st.divider()
    st.markdown("**Knowledge base**")
    st.caption(f"{knowledge_base_size()} synthetic documents, searched by meaning")
    card = tools.get_rate_card()
    if card["status"] == "current":
        st.caption(f"Rate card {card['id']}, valid until {card['valid_until']}")
    else:
        st.warning(card["warning"] + " Rates in drafts are marked indicative.")
    st.divider()
    st.markdown("**Review rules**")
    for rule in REVIEW_RULES:
        st.caption("• " + rule)

# ------------------------------------------------------------------ header
st.title("ConsultAI proposal assistant")
st.caption("Turns a client request into a draft proposal that cites the past projects it relied on. All data is synthetic.")
if demo:
    st.info("Demo mode: the search, the tools and the review rules run for real. The language model is a stand-in that "
            "returns fixed sample text, so the proposal wording is not real model output.")

# ------------------------------------------------------------------ input
choice = st.radio("Examples", list(EXAMPLES), horizontal=True, key="example")
if st.session_state.get("_applied_example") != choice:  # a new example replaces the text; ordinary edits do not
    st.session_state["_applied_example"] = choice
    st.session_state["request_text"] = EXAMPLES[choice]
text = st.text_area("Client request", key="request_text", height=110, placeholder="Describe what the client wants...")


async def run_pipeline(request: str, status) -> dict:
    """Run the agents, narrating each step into `status` and recording it for the Pipeline table."""
    llm = DemoLLM() if demo else get_llm()
    final: dict = {}
    steps: list[dict] = []
    started = last = time.perf_counter()
    async for node, data in agents.stream(request, llm):
        now = time.perf_counter()
        final.update(data)
        detail = describe_step(node, data)
        steps.append({"node": node, "seconds": now - last, "detail": detail})
        last = now
        status.write(f"**{STEP_TITLES.get(node, node)}**  {detail}  ({now - started:.1f} s)")
        if node == "reviewer" and data.get("issues"):
            status.write("Sent back to the Writer for one rewrite." if agents.should_revise(data["issues"], final.get("drafts", 1))
                         else "No rewrite left; unresolved issues stay with the draft.")
    final["_steps"], final["_seconds"], final["_request"] = steps, last - started, request
    return final


if st.button("Create draft", type="primary", disabled=len(text.strip()) < 10):
    st.session_state.pop("result", None)
    with st.status("Agents working...", expanded=True) as status:
        try:
            st.session_state["result"] = asyncio.run(run_pipeline(text, status))
        except Exception as err:  # show a clear message, not a stack trace
            status.update(label="Something went wrong", state="error")
            st.error(f"{type(err).__name__}: {err}")
            st.stop()
        status.update(label=f"Done in {st.session_state['result']['_seconds']:.1f} s", state="complete", expanded=False)

# ------------------------------------------------------------------ result (kept in session state, so it survives other clicks)
final = st.session_state.get("result")
if final:
    label, level = verdict(final)
    st.divider()
    st.caption("Request: " + final["_request"].strip().splitlines()[0][:140])
    steps_table = pd.DataFrame(trace_rows(final["_steps"]))

    if final.get("vague"):
        st.info("This request is too vague to draft. The Analyst needs to know:")
        st.markdown("\n".join(f"- {question}" for question in final["questions"]))
        st.markdown("**Pipeline**")
        show_table(steps_table)
    else:
        (st.success if level == "ok" else st.warning)(label)
        if level == "warn":
            st.caption("Unresolved issues are listed under Reviewer notes at the end of the proposal and in the Review tab.")
        rows = review_rows(final["rule_issues"], final["model_issues"])
        figures = st.columns(4)
        figures[0].metric("Sources found", len(final["matches"]), border=True)
        figures[1].metric("Draft attempts", final["drafts"], border=True)
        figures[2].metric("Checks passed", f"{sum(row['Result'] == 'Passed' for row in rows)} of {len(rows)}", border=True)
        figures[3].metric("Time", f"{final['_seconds']:.1f} s", border=True)

        proposal, sources, review, pipeline = st.tabs(["Proposal", "Sources", "Review", "Pipeline"])
        with proposal:
            if not final["matches"]:
                st.info("No similar past project found. The draft says so instead of inventing a reference.")
            st.markdown(final["draft"])
            st.download_button("Download as Markdown", final["draft"], file_name=final["saved_file"],
                               mime="text/markdown", on_click="ignore")
            st.caption(f"Saved as {final['saved_file']}")
        with sources:
            if final["matches"]:
                st.caption("The past projects and services the Writer was given, closest match first.")
                show_table(pd.DataFrame(sources_rows(final["matches"])))
            else:
                st.write("No document scored above the match threshold.")
        with review:
            st.caption("Deterministic rules run on every draft whatever the model wrote, followed by the model's own review.")
            show_table(pd.DataFrame(rows))
        with pipeline:
            st.caption("What each step did and how long it took.")
            show_table(steps_table)
