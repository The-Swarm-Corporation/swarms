"""Deterministic tests for a Swarms multi-agent workflow.

Run with:  pytest test_workflow.py -v
No API key and no network access are required: every agent receives a
fake LLM through the ``llm=`` parameter.
"""

import pytest
from pydantic import BaseModel

from swarms import Agent, SequentialWorkflow


class FakeLLM:
    """A scripted stand-in for a real model provider.

    It returns queued replies in order and records every task it
    receives, so tests can assert on the handoff between agents.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def run(self, task=None, *args, **kwargs):
        # Swarms passes the conversation as ``messages``; record both
        # shapes so tests can assert on what the agent actually saw.
        self.calls.append(kwargs.get("messages", task))
        if not self.replies:
            raise AssertionError("FakeLLM ran out of scripted replies")
        return self.replies.pop(0)

    __call__ = run


def make_agent(name, *replies, **kwargs):
    return Agent(
        agent_name=name,
        system_prompt=f"You are the {name}.",
        llm=FakeLLM(*replies),
        max_loops=1,
        print_on=False,
        **kwargs,
    )


def test_single_agent_returns_scripted_reply():
    agent = make_agent("Researcher", "FACTS")
    assert agent.run("Summarize the topic") == "FACTS"


def test_sequential_workflow_hands_output_to_next_agent():
    researcher = make_agent("Researcher", "FACTS")
    writer = make_agent("Writer", "POST")
    workflow = SequentialWorkflow(
        agents=[researcher, writer], output_type="final"
    )

    assert workflow.run("Write about testing") == "POST"
    # The writer must receive the researcher's output, not the raw task.
    assert "FACTS" in str(writer.llm.calls[0])


def test_workflow_is_deterministic_across_runs():
    def build():
        return SequentialWorkflow(
            agents=[
                make_agent("Researcher", "FACTS"),
                make_agent("Writer", "POST"),
            ],
            output_type="final",
        )

    assert build().run("topic") == build().run("topic") == "POST"


class Verdict(BaseModel):
    label: str
    confidence: float


def test_structured_output_is_validated():
    judge = make_agent(
        "Judge", '{"label": "SAFE", "confidence": 0.9}',
        output_schema=Verdict,
    )
    result = judge.run("Classify this post")
    assert result.label == "SAFE"
    assert result.confidence == 0.9


def test_invalid_structured_output_raises():
    judge = make_agent("Judge", "not json", output_schema=Verdict)
    with pytest.raises(Exception) as excinfo:
        judge.run("Classify this post")
    assert "Verdict" in str(excinfo.value)


class ExplodingLLM:
    def run(self, task=None, *args, **kwargs):
        raise RuntimeError("provider down")

    __call__ = run


def test_provider_failure_surfaces_as_error():
    agent = Agent(
        agent_name="Fragile",
        system_prompt="You are fragile.",
        llm=ExplodingLLM(),
        max_loops=1,
        print_on=False,
        retry_attempts=1,
    )
    with pytest.raises(Exception) as excinfo:
        agent.run("anything")
    assert "provider down" in str(excinfo.value)


def test_fake_llm_fails_loudly_when_script_is_exhausted():
    agent = make_agent("Researcher", "only reply")
    assert agent.run("first") == "only reply"
    with pytest.raises(Exception):
        agent.run("second")
