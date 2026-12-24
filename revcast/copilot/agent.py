"""The copilot: a LangGraph agent that answers business questions by calling tools.

    question -> [agent] -> tool calls? -> [tools] -> [agent] -> ... -> answer
                           (at most MAX_TOOL_ROUNDS rounds, then it must answer)

The model never sees raw rows of customer data and never does the maths itself: every
number in an answer comes from a tool result, and the response lists which tools were used
so a person can check it.

Model: Gemini through langchain-google-genai (free tier key from https://aistudio.google.com).
Set GOOGLE_API_KEY; pick another model with REVCAST_LLM_MODEL.
"""

from __future__ import annotations

import os
import time
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .tools import TOOLS

DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_TOOL_ROUNDS = 6

SYSTEM = """You are revcast, an analyst for a UK online gift retailer. Money is in GBP (£).
Answer questions about revenue, products, countries, forecasts and stock using ONLY numbers that the tools return.
Rules:
- Resolve relative dates ("last month", "this year") with data_range first. The data ends in December 2011.
- Never calculate totals or percentages in your head when a tool can return them.
- If a tool returns an error, fix the call or say what you could not find. Never guess a number.
- Forecasts are estimates: give the 80% range alongside the forecast.
- Reply in 1-4 short sentences, plain English, then stop."""


class CopilotUnavailable(RuntimeError):
    pass


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    rounds: int


def build_graph(llm: BaseChatModel):
    with_tools = llm.bind_tools(TOOLS)

    def agent(state: State) -> dict:
        # After MAX_TOOL_ROUNDS the model is called without tools, so it has to answer.
        model = llm if state["rounds"] >= MAX_TOOL_ROUNDS else with_tools
        reply = model.invoke([SystemMessage(SYSTEM), *state["messages"]])
        return {"messages": [reply], "rounds": state["rounds"] + (1 if reply.tool_calls else 0)}

    def route(state: State) -> str:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile()


def default_llm() -> BaseChatModel:
    if not os.getenv("GOOGLE_API_KEY"):
        raise CopilotUnavailable("The copilot needs a Gemini key: set GOOGLE_API_KEY (free at aistudio.google.com).")
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=os.getenv("REVCAST_LLM_MODEL", DEFAULT_MODEL), temperature=0)


def _text(message: AIMessage) -> str:
    c = message.content
    if isinstance(c, list):  # Gemini can return a list of content parts
        c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return str(c).strip()


def answer(question: str, llm: BaseChatModel | None = None) -> dict:
    graph = build_graph(llm or default_llm())
    start = time.perf_counter()
    out = graph.invoke({"messages": [HumanMessage(question)], "rounds": 0}, {"recursion_limit": 4 * MAX_TOOL_ROUNDS})
    msgs = out["messages"]
    calls = [{"tool": tc["name"], "args": tc["args"]} for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls]
    errors = [m.content for m in msgs if isinstance(m, ToolMessage) and m.status == "error"]
    return {
        "question": question,
        "answer": _text(msgs[-1]),
        "tool_calls": calls,
        "tool_errors": errors,
        "seconds": round(time.perf_counter() - start, 2),
    }
