"""Model factory: the one place that decides which chat model Fieldnote talks to."""

import os
from collections.abc import Iterable
from itertools import cycle

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

MODEL_ENV_VAR = "FIELDNOTE_MODEL"

DEFAULT_REPLY = "Hello! I'm Fieldnote, your support assistant. What can I help you with today?"


def get_model(replies: Iterable[str] | None = None) -> BaseChatModel:
    """Return a real chat model when FIELDNOTE_MODEL is set, otherwise a scripted fake.

    `replies` are the answers the fake gives, one per call, in order. Without them
    the fake repeats DEFAULT_REPLY forever. They are ignored when a real model is set.
    """
    model_id = os.environ.get(MODEL_ENV_VAR, "").strip()
    if model_id:
        return init_chat_model(model_id)
    if replies is None:
        return GenericFakeChatModel(messages=cycle([DEFAULT_REPLY]))
    return GenericFakeChatModel(messages=iter(list(replies)))
