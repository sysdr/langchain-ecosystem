"""Demo: triage two tickets, one through a tool call and one through JSON text that needs a retry."""

from fieldnote.testing import scripted_model, tool_call
from fieldnote.triage import TriageDecision, build_json_triage_chain, build_triage_chain

BILLING_TICKET = "I was charged twice for my November invoice. Please refund one of the charges."
OUTAGE_TICKET = "Our dashboard has returned 502 errors for every user since 09:00. Nothing loads."

BILLING_ARGS = {
    "category": "billing",
    "urgency": "high",
    "summary": "Customer was charged twice for the November invoice and wants one refunded.",
}

BAD_JSON = '{"category": "outage", "urgency": "urgent", "summary": "Dashboard returns 502 for all users."}'
GOOD_JSON = '{"category": "outage", "urgency": "critical", "summary": "Dashboard returns 502 for all users."}'


def show(decision: TriageDecision) -> str:
    return f"category={decision.category} urgency={decision.urgency} summary={decision.summary}"


def main() -> None:
    tool_model = scripted_model([tool_call("TriageDecision", BILLING_ARGS)])
    print(f"model: {type(tool_model).__name__}")
    decision = build_triage_chain(tool_model).invoke({"ticket": BILLING_TICKET})
    print(f"tool calling -> {type(decision).__name__}: {show(decision)}")

    json_model = scripted_model([BAD_JSON, GOOD_JSON])
    decision = build_json_triage_chain(json_model).invoke({"ticket": OUTAGE_TICKET})
    print(f"json text, first reply: {BAD_JSON}")
    print(f"repair prompt: {json_model.received[-1][-1].content}")
    print(f"json text -> {type(decision).__name__}: {show(decision)}")
    print(f"model calls on the json path: {len(json_model.received)}")


if __name__ == "__main__":
    main()
