"""Fieldnote's first conversation: one system message, one human message, one reply."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from fieldnote.models import get_model

SYSTEM_PROMPT = (
    "You are Fieldnote, the support assistant for a developer-tools company. "
    "Greet the customer by name in one short sentence and offer to help."
)


def build_greeting(customer_name: str) -> list[BaseMessage]:
    """The exact message list Fieldnote sends to open a conversation."""
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Hi, I'm {customer_name}. Can you help me with my account?"),
    ]


def greet(customer_name: str, model: BaseChatModel | None = None) -> AIMessage:
    """Send the greeting to a chat model and return its single AIMessage reply."""
    if model is None:
        model = get_model()
    return model.invoke(build_greeting(customer_name))
