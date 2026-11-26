# Lesson 1: Chat Models, Messages and the Offline Test Harness

If the first thing your code does is construct a provider's chat model, every test that touches it needs an API key and a network connection. In this lesson you put one switch in front of model construction, so tests never reach a provider unless you ask them to.

You build the first piece of **Fieldnote**, the support agent this course grows lesson by lesson. It's small: one function that greets a customer. What matters is the harness around it. Fieldnote gets a single model factory that hands out a **fake chat model** by default and a real provider only when you ask for one with an environment variable. From this lesson on, the whole test suite runs offline, gives the same result every time and costs nothing.

Versions used: Python 3.12, `langchain-core` 1.0.0, `langchain` 1.0.0, `pytest` 8.3.3.

## What a chat model actually receives

A chat model doesn't take a string. It takes a **list of messages**, and each message carries a role. LangChain represents each role with its own class:

| Class | `.type` | Who is speaking | Fieldnote uses it for |
|-------|---------|-----------------|------------------------|
| `SystemMessage` | `"system"` | You, the developer | Fieldnote's persona and rules |
| `HumanMessage` | `"human"` | The user | The customer's words |
| `AIMessage` | `"ai"` | The model | The reply that comes back |

You send a list. You get back **exactly one** `AIMessage`. That's the whole contract.

{{diagram:message-flow}}

Two consequences of that contract:

- **The conversation is a list you keep.** To continue it, append the `AIMessage`, append the next `HumanMessage`, and send the whole list again. `test_follow_up_sends_whole_history` builds exactly that list: system, human, ai, human.
- **The reply is a message, not a string.** `greet` returns the whole `AIMessage`, with `.type == "ai"` and the text in `.content` (`test_greet_returns_one_ai_message`). Return the message from your functions instead of unwrapping it early, so callers keep everything the model sent.

`invoke` also accepts a plain string as shorthand and still returns an `AIMessage` (`test_invoke_accepts_plain_string`). It's handy in a REPL, but Fieldnote always sends explicit lists, so you can see the system prompt.

## Fieldnote's first message list

Here's the greeting Fieldnote sends ([`code/fieldnote/greeting.py`](code/fieldnote/greeting.py)):

```python
def build_greeting(customer_name: str) -> list[BaseMessage]:
    """The exact message list Fieldnote sends to open a conversation."""
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Hi, I'm {customer_name}. Can you help me with my account?"),
    ]
```

Building the list and sending it are separate functions on purpose. `build_greeting` is plain data, so a test can check what Fieldnote *says* without any model at all. `greet` sends it and returns the `AIMessage` reply.

## The fake model: deterministic, free, and a little dumb

`langchain-core` ships fake chat models for tests. `GenericFakeChatModel` takes an iterator of replies and returns the next one, as a real `AIMessage`, each time you call `invoke` (`test_scripted_replies_come_back_in_order`).

It **ignores its input**: `test_default_fake_ignores_the_prompt` asks about a double charge and about an outage and gets the same answer to both. So the message list gets its own test, `test_greeting_is_system_then_human`, which checks `build_greeting` directly.

## One factory, one switch

All model construction goes through `get_model()` in [`code/fieldnote/models.py`](code/fieldnote/models.py):

```python
    model_id = os.environ.get(MODEL_ENV_VAR, "").strip()
    if model_id:
        return init_chat_model(model_id)
    if replies is None:
        return GenericFakeChatModel(messages=cycle([DEFAULT_REPLY]))
    return GenericFakeChatModel(messages=iter(list(replies)))
```

{{diagram:model-factory}}

What each branch does, and why:

- **`init_chat_model`** (from the `langchain` package) builds a provider's model from a `"provider:model"` string such as `anthropic:claude-sonnet-5-5`. Switching vendors becomes a config change (`test_env_var_switches_to_init_chat_model`).
- **`.strip()` treats a blank value as unset.** `export FIELDNOTE_MODEL=` shouldn't make Fieldnote start a provider with an empty name (`test_blank_env_var_keeps_fake`).
- **`cycle` versus `iter`.** The default fake cycles one reply, so the demo can call it any number of times. Replies you pass in come back once each, in order (`test_scripted_replies_come_back_in_order`).

The seam sits at the *model object*, not the HTTP layer, so you don't need recorded network traffic or mocked HTTP clients. Every chain, graph and agent you build later receives a `BaseChatModel`, so the fake can stand in anywhere.

## Guarding the tests from your shell

Suppose you export `FIELDNOTE_MODEL` in your shell to try the real model, then run `pytest`. Now every test calls a paid API, and every assertion on a scripted reply fails, because the real model never sees the replies you scripted.

[`code/tests/conftest.py`](code/tests/conftest.py) closes that gap with an autouse fixture, one that pytest applies to every test automatically:

```python
@pytest.fixture(autouse=True)
def offline_model(monkeypatch):
    """Keep every test on the fake model, even if the developer's shell sets FIELDNOTE_MODEL."""
    monkeypatch.delenv(MODEL_ENV_VAR, raising=False)
```

`test_fixture_clears_model_env_var` checks that the variable is absent inside a test. It's a weak check: it also passes when your shell never set the variable. To really exercise the fixture, run `FIELDNOTE_MODEL=anthropic:claude-sonnet-5-5 python -m pytest -v` and see the suite still pass offline. The one test that *wants* the variable sets it itself with `monkeypatch.setenv` and replaces `init_chat_model` with a stub, so even that path never touches the network.

## Running it

`python main.py` prints which model it used, then the full transcript, one line per message, labelled with its `.type`:

```text
model: GenericFakeChatModel
[system] You are Fieldnote, the support assistant for a developer-tools company. Greet the customer by name in one short sentence and offer to help.
[human] Hi, I'm Ada. Can you help me with my account?
[ai] Hello! I'm Fieldnote, your support assistant. What can I help you with today?
```

`test_main_prints_transcript` locks that output in. Notice that the fake's reply doesn't use Ada's name, even though the system prompt asks for it. You're looking at the "ignores its input" property in action.

## How you know it worked

- `python -m pytest -v` reports 12 passed, all offline.
- `python main.py` prints the four lines above, starting with `model: GenericFakeChatModel`.

## Takeaway

Construct every chat model in one place, `get_model()`, and let it hand out the fake by default. That single seam is what lets the rest of this course test Fieldnote offline, for free, with the same result every run.
