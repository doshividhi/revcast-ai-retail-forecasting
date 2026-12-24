"""The agent is tested with a scripted chat model so the graph, the tools and the guardrails are
checked without a network call. Answer quality with a real model is measured by `revcast eval`."""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from revcast.copilot import agent
from revcast.copilot.evals import matches, numbers_in
from revcast.copilot.tools import UnsafeSQL, run_sql, safe_query


class Scripted(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, i=0):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{i}", "type": "tool_call"}])


@pytest.mark.parametrize(
    "sql",
    [
        "drop table daily_revenue",
        "select 1; select 2",
        "select * from stg_lines",
        "select * from cancellations",
        "attach 'x.db'",
        "with t as (select * from stg_lines) select * from t",
    ],
)
def test_unsafe_sql_is_refused(warehouse, sql):
    with pytest.raises(UnsafeSQL):
        safe_query(sql)


def test_files_cannot_be_read_through_sql(warehouse):
    out = run_sql.invoke({"sql": "select * from read_csv('/etc/passwd')"})
    assert "error" in out and "root" not in str(out)


def test_results_are_capped(warehouse):
    out = safe_query("select * from daily_revenue")
    assert len(out["rows"]) == 50 and out["truncated"]


def test_agent_calls_a_tool_then_answers(warehouse):
    llm = Scripted(
        messages=iter(
            [
                call("get_kpis", {"start": "2026-09-01", "end": "2026-09-28"}),
                AIMessage("Net revenue was £10,660.10."),
            ]
        )
    )
    r = agent.answer("What was revenue in September?", llm=llm)
    assert r["tool_calls"] == [{"tool": "get_kpis", "args": {"start": "2026-09-01", "end": "2026-09-28"}}]
    assert r["answer"] == "Net revenue was £10,660.10." and not r["tool_errors"]


def test_tool_errors_go_back_to_the_model_instead_of_crashing(warehouse):
    llm = Scripted(messages=iter([call("revenue_trend", {"granularity": "year"}), AIMessage("I can't do yearly.")]))
    r = agent.answer("Revenue by year?", llm=llm)
    assert r["tool_errors"] and r["answer"] == "I can't do yearly."


def test_agent_is_forced_to_answer_after_max_rounds(warehouse):
    loop = [call("data_range", {}, i) for i in range(agent.MAX_TOOL_ROUNDS)]
    llm = Scripted(messages=iter([*loop, AIMessage("Stopping here.")]))
    r = agent.answer("Loop forever", llm=llm)
    assert len(r["tool_calls"]) == agent.MAX_TOOL_ROUNDS and r["answer"] == "Stopping here."


def test_missing_key_gives_a_clear_error():
    with pytest.raises(agent.CopilotUnavailable, match="GOOGLE_API_KEY"):
        agent.answer("hi")


def test_eval_number_matching():
    assert numbers_in("£1.43M and 34.7%") == [1.43e6, 34.7]
    assert matches("Net revenue was £1,433,125.67", 1433125.67)
    assert matches("about £1.43 million", 1433125.67)
    assert matches("up 34.7% on October", 34.7)
    assert not matches("about £1.2M", 1433125.67)
    assert matches("The top seller was the Rabbit Night Light", "RABBIT NIGHT LIGHT")
