import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from fieldnote.support import SUPPORT_PROMPT


def rendered(inputs):
    return [(m.type, m.content) for m in SUPPORT_PROMPT.invoke(inputs).to_messages()]


def test_prompt_declares_required_and_optional_variables():
    assert SUPPORT_PROMPT.input_variables == ["customer_name", "question"]
    assert SUPPORT_PROMPT.optional_variables == ["history"]
    assert SUPPORT_PROMPT.input_types["history"] == list[AnyMessage]


def test_first_turn_renders_system_then_question():
    messages = rendered({"customer_name": "Ada", "question": "Is the API down?"})

    assert [kind for kind, _ in messages] == ["system", "human"]
    assert "You are talking to Ada." in messages[0][1]
    assert messages[1] == ("human", "Is the API down?")


def test_history_lands_between_system_and_question():
    history = [HumanMessage(content="Hi, I'm Ada."), AIMessage(content="Hello Ada!")]

    messages = rendered(
        {"customer_name": "Ada", "history": history, "question": "When does my plan renew?"}
    )

    assert messages[1:] == [
        ("human", "Hi, I'm Ada."),
        ("ai", "Hello Ada!"),
        ("human", "When does my plan renew?"),
    ]
    assert messages[0][0] == "system"


def test_history_accepts_role_tuples():
    history = [("human", "Hi, I'm Ada."), ("ai", "Hello Ada!")]

    messages = rendered({"customer_name": "Ada", "history": history, "question": "Thanks"})

    assert [kind for kind, _ in messages] == ["system", "human", "ai", "human"]


def test_history_must_be_a_list():
    with pytest.raises(ValueError, match="history"):
        SUPPORT_PROMPT.invoke(
            {"customer_name": "Ada", "history": "we spoke yesterday", "question": "Hi"}
        )


def test_missing_variable_raises_key_error():
    with pytest.raises(KeyError, match="question"):
        SUPPORT_PROMPT.invoke({"customer_name": "Ada"})


def test_values_are_not_reparsed_as_templates():
    messages = rendered({"customer_name": "Ada", "question": "Why does {customer_name} fail?"})

    assert messages[-1] == ("human", "Why does {customer_name} fail?")
