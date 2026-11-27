import pytest
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from fieldnote.testing import scripted_model
from fieldnote.triage import JSON_TRIAGE_PROMPT, TRIAGE_PARSER, TriageDecision, build_json_triage_chain

TICKET = "Our dashboard has returned 502 errors for every user since 09:00."

GOOD_JSON = '{"category": "outage", "urgency": "critical", "summary": "Dashboard returns 502 for all users."}'
OUT_OF_ENUM_JSON = '{"category": "outage", "urgency": "urgent", "summary": "Dashboard returns 502 for all users."}'
PROSE = "This looks like an outage and it is very urgent."


def as_pairs(messages):
    return [(m.type, m.content) for m in messages]


def test_json_prompt_carries_the_schema_as_format_instructions():
    model = scripted_model([GOOD_JSON])

    build_json_triage_chain(model).invoke({"ticket": TICKET})

    assert JSON_TRIAGE_PROMPT.input_variables == ["ticket"]
    system, human = model.received[0]
    assert system.type == "system"
    assert "JSON" in system.content
    assert '"enum": ["low", "normal", "high", "critical"]' in system.content
    assert (human.type, human.content) == ("human", TICKET)


def test_valid_json_reply_parses_on_the_first_call():
    model = scripted_model([GOOD_JSON])

    decision = build_json_triage_chain(model).invoke({"ticket": TICKET})

    assert isinstance(decision, TriageDecision)
    assert (decision.category, decision.urgency) == ("outage", "critical")
    assert len(model.received) == 1


def test_json_inside_a_markdown_fence_is_accepted():
    model = scripted_model([f"```json\n{GOOD_JSON}\n```"])

    decision = build_json_triage_chain(model).invoke({"ticket": TICKET})

    assert decision.urgency == "critical"
    assert len(model.received) == 1


def test_parser_wraps_validation_error_in_output_parser_exception():
    with pytest.raises(OutputParserException) as caught:
        TRIAGE_PARSER.parse(OUT_OF_ENUM_JSON)

    assert isinstance(caught.value.__cause__, ValidationError)


def test_out_of_enum_json_is_re_prompted_once_with_the_error():
    model = scripted_model([OUT_OF_ENUM_JSON, GOOD_JSON])

    decision = build_json_triage_chain(model).invoke({"ticket": TICKET})

    assert decision.urgency == "critical"
    assert len(model.received) == 2
    first, second = model.received
    assert as_pairs(second[: len(first)]) == as_pairs(first)
    assert as_pairs(second[len(first) : len(first) + 1]) == [("ai", OUT_OF_ENUM_JSON)]
    repair = second[-1]
    assert repair.type == "human"
    assert repair.content.startswith("Your last reply could not be used: urgency: Input should be")
    assert len(second) == len(first) + 2


def test_malformed_json_is_re_prompted_once():
    model = scripted_model([PROSE, GOOD_JSON])

    decision = build_json_triage_chain(model).invoke({"ticket": TICKET})

    assert decision.category == "outage"
    assert len(model.received) == 2
    assert model.received[1][-1].content == (
        "Your last reply could not be used: it was not valid JSON. "
        "Reply again with only the JSON object, no other text."
    )


def test_second_bad_reply_raises_after_exactly_one_retry():
    model = scripted_model([PROSE, OUT_OF_ENUM_JSON, GOOD_JSON])

    with pytest.raises(OutputParserException) as caught:
        build_json_triage_chain(model).invoke({"ticket": TICKET})

    assert isinstance(caught.value.__cause__, ValidationError)
    assert len(model.received) == 2


def test_truncated_json_is_completed_silently():
    truncated = '{"category": "outage", "urgency": "critical", "summary": "Dashboard ret'
    model = scripted_model([truncated])

    decision = build_json_triage_chain(model).invoke({"ticket": TICKET})

    assert decision.summary == "Dashboard ret"
    assert len(model.received) == 1
