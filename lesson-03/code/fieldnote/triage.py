"""Ticket triage: turn one support ticket into a validated TriageDecision, by tool call or by JSON text."""

from typing import Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, Field, ValidationError

from fieldnote.models import get_model


class TriageDecision(BaseModel):
    """Fieldnote's triage decision for one support ticket."""

    category: Literal["billing", "bug", "outage", "account", "how_to"] = Field(
        description="Which team owns the ticket."
    )
    urgency: Literal["low", "normal", "high", "critical"] = Field(
        description=(
            "critical: the service is down for the customer; high: blocked with no workaround; "
            "normal: a workaround exists; low: a question or a request."
        )
    )
    summary: str = Field(
        description="One sentence for the support queue, written for an agent who has not read the ticket."
    )


TRIAGE_SYSTEM_PROMPT = (
    "You are Fieldnote's triage step. Read one support ticket and decide its category, "
    "its urgency and a one-sentence summary for the support queue."
)

TRIAGE_PROMPT = ChatPromptTemplate.from_messages(
    [("system", TRIAGE_SYSTEM_PROMPT), ("human", "{ticket}")]
)

TRIAGE_PARSER = PydanticOutputParser(pydantic_object=TriageDecision)

JSON_TRIAGE_PROMPT = ChatPromptTemplate.from_messages(
    [("system", TRIAGE_SYSTEM_PROMPT + "\n\n{format_instructions}"), ("human", "{ticket}")]
).partial(format_instructions=TRIAGE_PARSER.get_format_instructions())

REPAIR_PROMPT = "Your last reply could not be used: {problem}. Reply again with only the JSON object, no other text."


def require_decision(decision: TriageDecision | None) -> TriageDecision:
    """Turn with_structured_output's silent None (the model never called the tool) into an error."""
    if decision is None:
        raise OutputParserException("The model replied without calling the TriageDecision tool.")
    return decision


def build_triage_chain(model: BaseChatModel | None = None) -> Runnable[dict, TriageDecision]:
    """Tool-calling path: the schema is bound as a tool and the tool call's arguments are validated."""
    if model is None:
        model = get_model()
    return TRIAGE_PROMPT | model.with_structured_output(TriageDecision) | require_decision


def describe_problem(error: Exception) -> str:
    """A short, model-readable reason why a reply was rejected."""
    cause = error if isinstance(error, ValidationError) else error.__cause__
    if isinstance(cause, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in cause.errors()
        )
    return "it was not valid JSON"


def parse_with_one_retry(
    model: BaseChatModel,
    messages: list[BaseMessage],
    parser: PydanticOutputParser = TRIAGE_PARSER,
) -> TriageDecision:
    """Call the model and parse its text; on failure, show it the error and ask exactly once more."""
    reply = model.invoke(messages)
    try:
        return parser.invoke(reply)
    except OutputParserException as error:
        repair = HumanMessage(content=REPAIR_PROMPT.format(problem=describe_problem(error)))
        second_reply = model.invoke([*messages, reply, repair])
        return parser.invoke(second_reply)


def build_json_triage_chain(model: BaseChatModel | None = None) -> Runnable[dict, TriageDecision]:
    """JSON-text path: schema in the prompt, PydanticOutputParser on the reply, one re-prompt on failure."""
    if model is None:
        model = get_model()

    def triage_from_json(inputs: dict) -> TriageDecision:
        messages = JSON_TRIAGE_PROMPT.invoke(inputs).to_messages()
        return parse_with_one_retry(model, messages)

    return RunnableLambda(triage_from_json, name="json_triage")
