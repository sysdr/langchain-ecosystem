"""The support chain: Fieldnote's persona as a prompt template, piped into a model and a string parser."""

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable

from fieldnote.models import get_model

SUPPORT_SYSTEM_PROMPT = (
    "You are Fieldnote, the support assistant for a developer-tools company. "
    "You are talking to {customer_name}. "
    "Answer in at most three sentences and say plainly when you do not know."
)

SUPPORT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SUPPORT_SYSTEM_PROMPT),
        MessagesPlaceholder("history", optional=True),
        ("human", "{question}"),
    ]
)


def build_support_chain(model: BaseChatModel | None = None) -> Runnable[dict, str]:
    """Return prompt | model | StrOutputParser: a dict of variables in, the reply text out."""
    if model is None:
        model = get_model()
    return SUPPORT_PROMPT | model | StrOutputParser()
