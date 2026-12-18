# Testing Multi-Agent Workflows

Multi-agent workflows are hard to test for one simple reason: a real model
provider is slow, costs money, and answers differently every run. If your
test suite calls a live provider, a failure can mean your code broke, the
provider changed, or the model simply phrased things differently that day.

This guide shows a reproducible alternative. You inject a **fake LLM** into
each agent through the `llm=` parameter, script the replies it returns, and
assert on the workflow logic itself: the handoff between agents, the shape
of structured output, and what happens when a provider fails. Every example
here runs offline, needs no API key, and produces the same result on every
run.

## Why mock the provider, not the workflow

Test the parts you own. Your code decides the agent order, the prompts, the
output schema, and the error handling. The provider only decides the text.
When you mock at the provider boundary, a red test points at your logic,
not at a model's mood.

Keep two layers separate:

- **Mocked tests** run on every commit. They are fast, free, and
  deterministic, and they cover workflow structure, handoffs, validation,
  and failure handling.
- **Live provider tests** run rarely, for example nightly or before a
  release. They check that your prompts still produce usable output from a
  real model. Mark them clearly and keep them out of the default test run,
  so a provider outage never blocks your team.

The rest of this guide builds the mocked layer.

## A scripted fake LLM

An `Agent` accepts any object with a `run` method through `llm=`. Swarms
calls it with the conversation as `messages`, so your fake should record
what it receives and return replies from a script:

```python
class FakeLLM:
    """A scripted stand-in for a real model provider.

    It returns queued replies in order and records every conversation it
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
```

Two details matter. First, the fake **fails loudly** when the script runs
out. A workflow that calls an agent more times than you expected is a bug,
and the test should say so instead of returning empty text. Second, the
fake **records its input**. Most multi-agent bugs live in the handoff: the
second agent receives the raw task instead of the first agent's output, or
receives it twice. Recording the conversation lets you assert on that
directly.

Wrap agent creation in a small helper so every test builds agents the same
way:

```python
from swarms import Agent, SequentialWorkflow


def make_agent(name, *replies, **kwargs):
    return Agent(
        agent_name=name,
        system_prompt=f"You are the {name}.",
        llm=FakeLLM(*replies),
        max_loops=1,
        print_on=False,
        **kwargs,
    )
```

Pin `max_loops=1` in tests. Autonomous looping is a production behavior;
in a unit test it only adds calls you did not script.

## Test the handoff, not the prose

Start with the smallest useful assertions. A single agent returns its
scripted reply, and a sequential workflow passes each output to the next
agent:

```python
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
```

Notice what these tests do not assert: wording quality. `"FACTS"` and
`"POST"` are markers, not realistic model output. Markers make failures
readable. When a test breaks, you see exactly which stage produced the
wrong value.

Determinism is worth an explicit test, because it is the property the
whole approach buys you:

```python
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
```

## Validate structured output

When an agent must return data instead of prose, pass a Pydantic model as
`output_schema`. Swarms validates the reply against the schema and returns
a model instance. Test both directions: a valid reply parses, and an
invalid reply raises instead of leaking malformed data downstream.

```python
from pydantic import BaseModel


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
```

The invalid case is the important one. In production, a model will
eventually return prose where you asked for JSON. Your workflow should
surface that as a clear error at the boundary, not as a confusing failure
three agents later.

## Handle provider failure on purpose

Providers time out, rate-limit, and go down. Decide in advance what your
workflow does then, and pin that behavior with a test. A fake that always
raises makes the failure controlled and repeatable:

```python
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
```

Set `retry_attempts=1` so the test exercises the failure path once instead
of waiting through production retries. The assertion checks that the
original cause survives in the error message. An error that hides why the
provider failed costs you debugging time during a real incident.

The exhausted-script case belongs in the same family. If a workflow calls
an agent more often than the script allows, the fake raises, and the test
fails with a message that names the problem:

```python
def test_fake_llm_fails_loudly_when_script_is_exhausted():
    agent = make_agent("Researcher", "only reply")
    assert agent.run("first") == "only reply"
    with pytest.raises(Exception):
        agent.run("second")
```

## Run the suite

Save the examples above in one file, for example `test_workflow.py`, then
run:

```bash
pip install swarms pytest pydantic
pytest test_workflow.py -v
```

You need no API key and no network access. The suite finishes in about a
second, so it fits in a pre-commit hook and in CI on every push.

## Add live provider tests separately

Mocked tests prove your workflow logic. They cannot prove that a real
model follows your prompts. Cover that with a small live layer:

- Mark live tests, for example with a `live` pytest marker, and exclude
  them from the default run.
- Assert on structure, not exact wording: the reply parses against your
  schema, the label is one of the allowed values, the output is non-empty.
- Run them on a schedule or before releases, with a real API key from your
  secret store. Never commit the key, and never let a live test run in a
  pull request from a fork.

When a live test fails, you learn something about the provider or your
prompt. When a mocked test fails, you learn something about your code.
Keeping the two signals apart is what makes both of them trustworthy.

## Checklist

- Inject a fake LLM through `llm=` and script its replies.
- Record what each agent receives and assert on the handoff.
- Use markers instead of realistic prose, so failures name the stage.
- Test structured output in both directions: valid parses, invalid raises.
- Pin provider-failure behavior with a fake that raises on purpose.
- Keep live provider tests marked, structural, and out of the default run.
