from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import HumanMessage

from fieldnote.testing import RecordingChatModel, recording_model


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
