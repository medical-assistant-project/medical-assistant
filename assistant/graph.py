"""The workflow, built with LangGraph.

orchestrator -> image / clinical / lab (in parallel) -> research -> verifier
verifier -> second look and/or targeted research -> verifier again   (feedback loop)
verifier -> report
"""
import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import agents, metrics


class State(TypedDict, total=False):
    """Shared state: every agent reads from it and writes to it."""
    # inputs
    image: bytes
    symptoms_text: str
    lab_rows: list
    pdf: bytes
    # orchestrator
    plan: list
    focus: str
    # findings
    image_result: dict
    clinical_result: dict
    lab_result: list
    evidence: list
    verification: dict
    reviews: int
    report: dict
    # these two grow: new items are added to the old ones
    queries: Annotated[list, operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]


def after_orchestrator(state):
    return state["plan"] or ["research"]


def after_verifier(state):
    retry = state["verification"]["retry"]
    if "image" in retry:
        return "second_look"          # the targeted search runs right after it
    if "research" in retry:
        return "research"
    return "report"


def build():
    g = StateGraph(State)
    for name, fn in [("orchestrator", agents.orchestrator), ("image", agents.image_agent),
                     ("clinical", agents.clinical_agent), ("lab", agents.lab_agent),
                     ("research", agents.research_agent), ("verifier", agents.verifier),
                     ("second_look", agents.second_look), ("report_writer", agents.report_agent)]:
        g.add_node(name, fn)
    g.add_edge(START, "orchestrator")
    g.add_conditional_edges("orchestrator", after_orchestrator, ["image", "clinical", "lab", "research"])
    for name in ("image", "clinical", "lab", "second_look"):
        g.add_edge(name, "research")
    g.add_edge("research", "verifier")
    g.add_conditional_edges("verifier", after_verifier,
                            {"second_look": "second_look", "research": "research", "report": "report_writer"})
    g.add_edge("report_writer", END)
    return g.compile()


GRAPH = build()


def run(image=None, symptoms="", labs=None, pdf=None, on_step=None):
    """Run one case. on_step(entry) is called after each agent, for live progress."""
    m = metrics.new_run()
    inputs = {"symptoms_text": symptoms or "", "lab_rows": labs or [], "reviews": 0}
    if image:
        inputs["image"] = image
    if pdf:
        inputs["pdf"] = pdf
    shown, state = 0, inputs
    for state in GRAPH.stream(inputs, stream_mode="values"):
        for entry in state.get("trace", [])[shown:]:
            if on_step:
                on_step(entry)
        shown = len(state.get("trace", []))
    return {**state, "metrics": m.summary()}
