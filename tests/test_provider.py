import json
import os

import dotenv
import httpx
import pytest

dotenv.load_dotenv()

from agentia import Agent  # noqa: E402
from agentia.llm import get_provider  # noqa: E402


@pytest.fixture(autouse=True)
def openai_api_key(monkeypatch: pytest.MonkeyPatch):
    # These tests never call the OpenAI API, but the provider requires a key.
    if not os.environ.get("OPENAI_API_KEY"):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_deltas", [True, False])
async def test_stream_ids_are_scoped_to_each_output_item(stream_deltas: bool):
    reasoning = {
        "type": "reasoning",
        "summary": [
            {"type": "summary_text", "text": "First"},
            {"type": "summary_text", "text": "Second"},
        ],
    }
    message = {"type": "message", "content": [{"type": "output_text", "text": "OK"}]}
    events = [{"type": "response.output_item.added", "item": {"type": "reasoning"}}]
    if stream_deltas:
        events.extend(
            [
                {"type": "response.reasoning_summary_text.delta", "delta": "First"},
                {"type": "response.reasoning_summary_part.added", "summary_index": 1},
                {"type": "response.reasoning_summary_text.delta", "delta": "Second"},
            ]
        )
    events.append({"type": "response.output_item.done", "item": reasoning})
    events.append({"type": "response.output_item.added", "item": {"type": "message"}})
    if stream_deltas:
        events.append({"type": "response.output_text.delta", "delta": "OK"})
    events.append({"type": "response.output_item.done", "item": message})

    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
    agent = Agent(model="openai:gpt-5-nano:think")
    async with httpx.AsyncClient(transport=transport) as client:
        stream = agent.provider.stream("", [], agent.tools, agent.options, client)
        parts = [part.model_dump() async for part in stream]

    blocks = parts[1:-1]  # Exclude turn-start and turn-end.
    reasoning_id = blocks[0]["id"]
    text_id = blocks[-1]["id"]
    assert reasoning_id != text_id
    deltas = ["First", "\n\n", "Second"] if stream_deltas else ["First\n\nSecond"]
    assert [(p["type"], p["id"], p.get("delta")) for p in blocks] == [
        ("reasoning-start", reasoning_id, None),
        *(("reasoning-delta", reasoning_id, delta) for delta in deltas),
        ("reasoning-end", reasoning_id, None),
        ("text-start", text_id, None),
        ("text-delta", text_id, "OK"),
        ("text-end", text_id, None),
    ]


class TestModelImmutability:
    def test_agent_model_is_readonly(self):
        agent = Agent(model="openai/gpt-5-nano")
        assert agent.model == "openai/gpt-5-nano"
        with pytest.raises(AttributeError):
            agent.model = "openai/gpt-5-mini"  # type: ignore[misc]

    def test_provider_model_is_readonly(self):
        provider = get_provider("openai:gpt-5-nano")
        assert provider.model == "gpt-5-nano"
        with pytest.raises(AttributeError):
            provider.model = "gpt-5-mini"  # type: ignore[misc]

    def test_provider_model_strips_think_suffix(self):
        provider = get_provider("openai:gpt-5-nano:think")
        assert provider.model == "gpt-5-nano"

    def test_openrouter_model_is_readonly(self):
        provider = get_provider("openrouter:openai/gpt-5-nano")
        assert provider.model == "openai/gpt-5-nano"
        with pytest.raises(AttributeError):
            provider.model = "openai/gpt-5-mini"  # type: ignore[misc]


class TestGetContextLength:
    @pytest.mark.asyncio
    async def test_openrouter_context_length(self):
        provider = get_provider("openrouter:openai/gpt-5-nano")
        ctx = await provider.get_context_length()
        assert isinstance(ctx, int)
        assert ctx > 0

    @pytest.mark.asyncio
    async def test_openrouter_context_length_cached(self):
        provider = get_provider("openrouter:openai/gpt-5-nano")
        ctx1 = await provider.get_context_length()
        ctx2 = await provider.get_context_length()
        assert ctx1 == ctx2

    @pytest.mark.asyncio
    async def test_openai_context_length(self):
        provider = get_provider("openai:gpt-5-nano")
        ctx = await provider.get_context_length()
        assert isinstance(ctx, int)
        assert ctx > 0

    @pytest.mark.asyncio
    async def test_agent_context_length(self):
        agent = Agent(model="openai/gpt-5-nano")
        ctx = await agent.get_max_context_length()
        assert isinstance(ctx, int)
        assert ctx > 0
