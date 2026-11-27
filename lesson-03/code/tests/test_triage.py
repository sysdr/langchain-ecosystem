import pytest
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from fieldnote.testing import scripted_model, tool_call
from fieldnote.triage import TRIAGE_SYSTEM_PROMPT, TriageDecision, build_triage_chain

TICKET = "I was charged twice for my November invoice."

VALID_ARGS = {"category": "billing", "urgency": "high", "summary": "Charged twice for November."}


def as_pairs(messages):
    return [(m.type, m.content) for m in messages]


def test_schema_has_closed_choices_and_three_required_fields():
    schema = TriageDecision.model_json_schema()

    assert schema["required"] == ["category", "urgency", "summary"]
    assert schema["properties"]["category"]["enum"] == ["billing", "bug", "outage", "account", "how_to"]
    assert schema["properties"]["urgency"]["enum"] == ["low", "normal", "high", "critical"]


def test_decision_rejects_value_outside_the_enum():
    with pytest.raises(ValidationError) as caught:
        TriageDecision(category="billing", urgency="urgent", summary="Charged twice.")

    assert [error["loc"] for error in caught.value.errors()] == [("urgency",)]


def test_schema_is_bound_to_the_model_as_a_tool():
    model = scripted_model([tool_call("TriageDecision", VALID_ARGS)])

    build_triage_chain(model).invoke({"ticket": TICKET})

    assert len(model.bound_tools) == 1
    function = model.bound_tools[0]["function"]
    assert function["name"] == "TriageDecision"
    assert function["description"] == "Fieldnote's triage decision for one support ticket."
    assert function["parameters"]["properties"]["urgency"]["enum"] == ["low", "normal", "high", "critical"]
    assert function["parameters"]["properties"]["category"]["description"] == "Which team owns the ticket."


def test_tool_call_becomes_a_triage_decision():
    model = scripted_model([tool_call("TriageDecision", VALID_ARGS)])

    decision = build_triage_chain(model).invoke({"ticket": TICKET})

    assert isinstance(decision, TriageDecision)
    assert decision.model_dump() == VALID_ARGS


def test_triage_prompt_reaches_the_model():
    model = scripted_model([tool_call("TriageDecision", VALID_ARGS)])

    build_triage_chain(model).invoke({"ticket": TICKET})

    assert as_pairs(model.received[0]) == [("system", TRIAGE_SYSTEM_PROMPT), ("human", TICKET)]


def test_tool_call_outside_the_enum_raises_validation_error_without_retry():
    bad_args = {**VALID_ARGS, "urgency": "urgent"}
    model = scripted_model([tool_call("TriageDecision", bad_args), tool_call("TriageDecision", VALID_ARGS)])

    with pytest.raises(ValidationError):
        build_triage_chain(model).invoke({"ticket": TICKET})

    assert len(model.received) == 1


def test_plain_text_reply_makes_with_structured_output_return_none():
    model = scripted_model(["This is a billing problem, fairly urgent."])

    result = model.with_structured_output(TriageDecision).invoke(TICKET)

    assert result is None


def test_triage_chain_turns_a_missing_tool_call_into_an_error():
    model = scripted_model(["This is a billing problem, fairly urgent."])

    with pytest.raises(OutputParserException, match="without calling the TriageDecision tool"):
        build_triage_chain(model).invoke({"ticket": TICKET})


def test_model_without_bind_tools_cannot_build_the_chain():
    with pytest.raises(NotImplementedError):
        build_triage_chain()
