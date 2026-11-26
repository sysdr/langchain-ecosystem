import os

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from fieldnote import models
from fieldnote.models import DEFAULT_REPLY, MODEL_ENV_VAR, get_model


def test_fixture_clears_model_env_var():
    assert MODEL_ENV_VAR not in os.environ


def test_default_model_is_fake():
    assert isinstance(get_model(), GenericFakeChatModel)


def test_blank_env_var_keeps_fake(monkeypatch):
    monkeypatch.setenv(MODEL_ENV_VAR, "   ")
    assert isinstance(get_model(), GenericFakeChatModel)


def test_env_var_switches_to_init_chat_model(monkeypatch):
    calls = []
    real_model = object()

    def fake_init_chat_model(model_id, **kwargs):
        calls.append(model_id)
        return real_model

    monkeypatch.setattr(models, "init_chat_model", fake_init_chat_model)
    monkeypatch.setenv(MODEL_ENV_VAR, "anthropic:claude-sonnet-5-5")

    assert get_model() is real_model
    assert calls == ["anthropic:claude-sonnet-5-5"]


def test_scripted_replies_come_back_in_order():
    model = get_model(["first answer", "second answer"])
    question = [HumanMessage(content="Anything")]

    assert model.invoke(question).content == "first answer"
    assert model.invoke(question).content == "second answer"


def test_default_fake_ignores_the_prompt():
    model = get_model()
    about_billing = model.invoke([HumanMessage(content="Why was I charged twice?")])
    about_outage = model.invoke([HumanMessage(content="Is the API down?")])

    assert about_billing.content == DEFAULT_REPLY
    assert about_outage.content == DEFAULT_REPLY


def test_invoke_accepts_plain_string():
    reply = get_model(["pong"]).invoke("ping")

    assert isinstance(reply, AIMessage)
    assert reply.content == "pong"
