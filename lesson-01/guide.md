# Guide: build the Fieldnote skeleton

You'll end with a package that returns a fake chat model by default, a greeting function, a demo script and 12 passing offline tests. Work inside `code/`.

## Step 1: Pin the dependencies

Create `requirements.txt`:

```text
langchain-core==1.0.0
langchain==1.0.0
pytest==8.3.3
```

`langchain-core` provides messages and the fake models. `langchain` provides `init_chat_model`. Install them:

```bash
pip install -r requirements.txt
```

## Step 2: Tell pytest where things live

Create `pytest.ini` so tests can import `fieldnote` and `main` from the project root:

```ini
[pytest]
testpaths = tests
pythonpath = .
```

## Step 3: Write the model factory

Create `fieldnote/__init__.py` (a one-line docstring is enough) and `fieldnote/models.py`. The factory reads one environment variable and falls back to a scripted fake:

```python
MODEL_ENV_VAR = "FIELDNOTE_MODEL"

DEFAULT_REPLY = "Hello! I'm Fieldnote, your support assistant. What can I help you with today?"
```

```python
    model_id = os.environ.get(MODEL_ENV_VAR, "").strip()
    if model_id:
        return init_chat_model(model_id)
    if replies is None:
        return GenericFakeChatModel(messages=cycle([DEFAULT_REPLY]))
    return GenericFakeChatModel(messages=iter(list(replies)))
```

Check these details:

- Import `init_chat_model` at module level with `from langchain.chat_models import init_chat_model`. The test in Step 6 replaces it through `monkeypatch.setattr(models, "init_chat_model", ...)`, and that only works if `models.py` looks the name up in its own namespace.
- The default uses `cycle` so it never runs out. Caller-supplied replies use `iter` so they come back once each, in order.

## Step 4: Build and send the greeting

Create `fieldnote/greeting.py`. Keep building the message list separate from sending it:

```python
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
```

`greet` takes an optional `model` so tests can inject a fake with scripted replies.

## Step 5: Add the demo

Create `main.py`. It prints the model class, then every message with its `.type`:

```python
def main() -> None:
    model = get_model()
    print(f"model: {type(model).__name__}")
    reply = greet("Ada", model=model)
    for message in [*build_greeting("Ada"), reply]:
        print(f"[{message.type}] {message.content}")
```

Run it:

```bash
python main.py
```

You should see `model: GenericFakeChatModel`, then `[system]`, `[human]` and `[ai]` lines.

## Step 6: Keep the tests offline, then write them

Create `tests/conftest.py` with an autouse fixture that removes `FIELDNOTE_MODEL` before every test:

```python
@pytest.fixture(autouse=True)
def offline_model(monkeypatch):
    """Keep every test on the fake model, even if the developer's shell sets FIELDNOTE_MODEL."""
    monkeypatch.delenv(MODEL_ENV_VAR, raising=False)
```

Then add the three test files:

- `tests/test_models.py`: the factory picks the fake when the variable is unset or blank, passes the exact string to `init_chat_model` when it's set, replays scripted replies in order, ignores the prompt, and accepts a plain string.
- `tests/test_greeting.py`: the greeting is a `SystemMessage` then a `HumanMessage`, `greet` returns one `AIMessage`, and a follow-up resends the whole history.
- `tests/test_main.py`: the demo prints the exact four-line transcript.

Here's the test for the real-model branch. It never touches the network:

```python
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
```

## Step 7: Run the suite

```bash
python -m pytest -v
```

**Success:** 12 tests pass, each listed by name, with no API key and no network.
