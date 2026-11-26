# Lesson 1 summary: Chat Models, Messages and the Offline Test Harness

**Concept.** A chat model takes a list of messages and returns exactly one `AIMessage`. Roles are classes: `SystemMessage` (`.type == "system"`), `HumanMessage` (`"human"`) and `AIMessage` (`"ai"`). A conversation is a list you append to and resend. `invoke` also accepts a plain string, which becomes a `HumanMessage`.

**Built (Fieldnote skeleton, `code/`).**
- `fieldnote/models.py`: `get_model(replies=None)` is the single place where models are created. If the `FIELDNOTE_MODEL` env var (constant `MODEL_ENV_VAR`) is set and not blank, it returns `init_chat_model(model_id)` (from `langchain.chat_models`, imported at module level so tests can monkeypatch it). Otherwise it returns `GenericFakeChatModel`: `cycle([DEFAULT_REPLY])` by default, or `iter(replies)` for scripted replies used once each, in order.
- `fieldnote/greeting.py`: `SYSTEM_PROMPT`, `build_greeting(name)` returns `[SystemMessage, HumanMessage]`, and `greet(name, model=None)` invokes the model and returns the `AIMessage`.
- `main.py`: prints `model: <class>` and then `[type] content` for each message in the transcript.
- `tests/conftest.py`: an autouse fixture deletes `FIELDNOTE_MODEL` so the suite never calls a paid API.
- 12 pytest tests covering message types, factory branches (with `init_chat_model` stubbed), scripted reply order and the demo output.

**Key rules carried forward.** The fake ignores its input, so tests check the messages sent separately from the reply received. Every chain and agent takes a `BaseChatModel` from `get_model`. Real providers use `"provider:model"` strings (for example `anthropic:claude-sonnet-5-5`), need their integration package and API key, and require no code change.

**Versions.** Python 3.12, langchain-core 1.0.0, langchain 1.0.0, pytest 8.3.3.
