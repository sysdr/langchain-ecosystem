from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import HumanMessage

from fieldnote.testing import RecordingChatModel, recording_model, scripted_model, tool_call


def test_recording_model_keeps_every_call_in_order():
    model = recording_model(["first", "second"])

    assert model.invoke([HumanMessage(content="billing")]).content == "first"
    assert model.invoke([HumanMessage(content="outage")]).content == "second"

    assert isinstance(model, RecordingChatModel)
    assert isinstance(model, GenericFakeChatModel)
    assert [[m.content for m in call] for call in model.received] == [["billing"], ["outage"]]


def test_recording_models_do_not_share_history():
    a = recording_model(["x"])
    b = recording_model(["y"])

    a.invoke("only a")

    assert len(a.received) == 1
    assert b.received == []


def test_tool_calling_fake_binds_tools_and_replays_tool_calls_or_text():
    model = scripted_model([tool_call("lookup", {"q": "refund"}), "plain text"])

    lookup = {
        "name": "lookup",
        "description": "Look up a policy.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
    }
    bound = model.bind_tools([lookup])
    first = bound.invoke("Find the refund policy")
    second = bound.invoke("And now?")

    assert isinstance(model, RecordingChatModel)
    assert [tool["function"]["name"] for tool in model.bound_tools] == ["lookup"]
    assert first.tool_calls[0]["name"] == "lookup"
    assert first.tool_calls[0]["args"] == {"q": "refund"}
    assert (second.content, second.tool_calls) == ("plain text", [])
    assert len(model.received) == 2
