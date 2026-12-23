"""Streamlit screen:  streamlit run ui/app.py"""
import asyncio
import time

import streamlit as st

from consultai.agents import stream
from consultai.demo_llm import DemoLLM
from consultai.llm import active_model, get_llm, provider_name

st.set_page_config(page_title="ConsultAI proposal assistant", page_icon=None, layout="wide")
st.title("ConsultAI proposal assistant")
st.caption("Turns a client request into a draft proposal with cited sources. All data is synthetic.")

EXAMPLES = {
    "Bank: reports to the cloud": "We want to move our bank's monthly regulatory reports to the cloud. We have about 40 reports and a strict data-residency rule.",
    "Vague request": "make us digital",
    "No matching project": "design a rocket engine for a satellite launch",
    "Insurance: claims": "Our insurance company gets thousands of motor claims by email and staff retype everything. We want to speed up first response.",
}
STEPS = {"analyst": "Analyst: reading the request", "research": "Research: searching past projects and the rate card",
         "writer": "Writer: drafting the proposal", "reviewer": "Reviewer: checking the draft", "finish": "Saving the draft"}

with st.sidebar:
    demo = st.toggle("Demo mode (no model needed)", value=provider_name() == "demo",
                     help="Uses fixed sample text instead of a model, to demonstrate the interface. Turn off to use the model set by CONSULTAI_PROVIDER in .env.")
    st.write("Model:", "demo stand-in" if demo else (active_model() or "not set (set CONSULTAI_MODEL in .env)"))
    pick = st.selectbox("Try an example", ["(type your own)"] + list(EXAMPLES))

text = st.text_area("Client request", value=EXAMPLES.get(pick, ""), height=120, placeholder="Describe what the client wants...")


async def run_live(request, box):
    llm = DemoLLM() if demo else get_llm()
    final, t0 = {}, time.perf_counter()
    async for node, data in stream(request, llm):
        final.update(data)
        box.write(f"{STEPS.get(node, node)}  ({time.perf_counter() - t0:.1f}s)")
        if node == "reviewer" and data.get("issues"):
            box.warning("Reviewer found issues: " + "; ".join(data["issues"]))
    return final, time.perf_counter() - t0


if st.button("Create draft", type="primary", disabled=len(text.strip()) < 10):
    with st.status("Agents working...", expanded=True) as status:
        try:
            final, secs = asyncio.run(run_live(text, st))
        except Exception as err:  # show a friendly message, not a stack trace
            status.update(label="Something went wrong", state="error")
            st.error(f"{type(err).__name__}: {err}")
            st.stop()
        status.update(label=f"Done in {secs:.1f}s", state="complete", expanded=False)

    if final.get("vague"):
        st.info("This request is too vague to draft. Clarifying questions:")
        for q in final["questions"]:
            st.write("-", q)
    else:
        left, right = st.columns([3, 1])
        with left:
            st.subheader("Draft")
            st.markdown(final["draft"])
        with right:
            st.subheader("Review")
            st.success("Approved") if final["approved"] else st.warning("Needs human review")
            st.subheader("Sources used")
            for m in final["matches"] or []:
                st.write(f"**{m['doc_id']}**  {m['title']}  \nscore {m['score']}  ({m['status'] or 'n/a'})")
            if not final["matches"]:
                st.write("No similar past project found.")
            st.caption(f"Saved as {final['saved_file']}")
