from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from fieldnote.greeting import SYSTEM_PROMPT, build_greeting, greet
from fieldnote.models import DEFAULT_REPLY, get_model


def test_greeting_is_system_then_human():
    messages = build_greeting("Ada")

    assert [type(m) for m in messages] == [SystemMessage, HumanMessage]
    assert [m.type for m in messages] == ["system", "human"]
    assert messages[0].content == SYSTEM_PROMPT
    assert "Ada" in messages[1].content


def test_greet_returns_one_ai_message():
    reply = greet("Ada", model=get_model(["Hi Ada, how can I help?"]))

    assert isinstance(reply, AIMessage)
    assert reply.type == "ai"
    assert reply.content == "Hi Ada, how can I help?"


def test_greet_defaults_to_fake_model():
    assert greet("Ada").content == DEFAULT_REPLY


def test_follow_up_sends_whole_history():
    model = get_model(["Hi Ada, how can I help?", "Your plan renews on the 1st."])
    history = build_greeting("Ada")
    history.append(model.invoke(history))
    history.append(HumanMessage(content="When does my plan renew?"))

    answer = model.invoke(history)

    assert [m.type for m in history] == ["system", "human", "ai", "human"]
    assert answer.content == "Your plan renews on the 1st."
