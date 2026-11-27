# Day 2: Prompt Templates and Runnable Composition

Yesterday Fieldnote built its message list by hand, inside a function. That works for one greeting. It stops working the moment you have a persona, a customer name, a growing conversation and a new question that all need to land in the right slots, every time, for every caller.

Today you turn that hand-built list into a **prompt template**, snap it onto the model and a parser with the `|` operator, and get one object, the *support chain*, that takes a dict and returns a string. Then you write the tests most tutorials skip: tests that read the exact prompt the model received.

Versions used: Python 3.12, `langchain-core` 1.0.0, `langchain` 1.0.0, `pytest` 8.3.3.

## The bug an output-only test can't see

Lesson 1 showed that the fake model ignores its input. Here is a hypothetical to show why that matters: suppose someone edits the prompt and moves the history *after* the new question. The model would then read the conversation in the wrong order. A test that only checks the reply still passes, because the fake returns its scripted line whatever it is sent.

So a chain test needs two assertions: what came out, **and what went in**. This lesson builds the tool for the second one.

## A prompt template is a function from a dict to messages

A `ChatPromptTemplate` is a list of message slots. Some slots hold text with `{variables}`, and one slot, a `MessagesPlaceholder`, holds a whole list of earlier messages. Here is Fieldnote's ([`code/fieldnote/support.py`](code/fieldnote/support.py)):

```python
SUPPORT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SUPPORT_SYSTEM_PROMPT),
        MessagesPlaceholder("history", optional=True),
        ("human", "{question}"),
    ]
)
```

`SUPPORT_SYSTEM_PROMPT` contains `{customer_name}`, so the template has three inputs. LangChain works them out for you, and the template records them:

| Variable | Where it goes | Required? | Declared type |
|----------|---------------|-----------|---------------|
| `customer_name` | inside the system message | yes | `str` |
| `history` | between system and question | no (`optional=True`) | `list[AnyMessage]` |
| `question` | the last human message | yes | `str` |

`test_prompt_declares_required_and_optional_variables` pins that table down: `input_variables` is `["customer_name", "question"]`, `optional_variables` is `["history"]`, and `input_types["history"]` is `list[AnyMessage]`. Because `history` is optional, a first-turn call doesn't have to pass `history: []`. It renders as just system plus question (`test_first_turn_renders_system_then_question`).

### What the placeholder does with history

When history is present, the placeholder splices it in, in order, between the persona and the new question (`test_history_lands_between_system_and_question`). It accepts message objects or `("human", "...")` / `("ai", "...")` tuples, and converts tuples to real messages (`test_history_accepts_role_tuples`).

It also refuses bad input loudly. Pass a string as history and you get a `ValueError` (`test_history_must_be_a_list`); forget `question` and you get a `KeyError` that names it (`test_missing_variable_raises_key_error`). A broken prompt fails fast instead of reaching the model.

### Customer text can't inject template variables

A customer who types `Why does {customer_name} fail?` gets that string sent verbatim. Variable *values* are inserted, never re-parsed as templates (`test_values_are_not_reparsed_as_templates`).

## Compose: prompt | model | parser

Every piece here is a **Runnable**: an object with `invoke`, `batch` and `stream`. The `|` operator joins Runnables into a `RunnableSequence`, where each step's output is the next step's input.

{{diagram:support-chain}}

```python
def build_support_chain(model: BaseChatModel | None = None) -> Runnable[dict, str]:
    """Return prompt | model | StrOutputParser: a dict of variables in, the reply text out."""
    if model is None:
        model = get_model()
    return SUPPORT_PROMPT | model | StrOutputParser()
```

Follow the types along the pipe:

1. **dict to `ChatPromptValue`.** The prompt fills its slots. A `ChatPromptValue` is a wrapper around the message list; `.to_messages()` unwraps it.
2. **`ChatPromptValue` to `AIMessage`.** The model takes the messages and returns one reply, exactly as in lesson 1.
3. **`AIMessage` to `str`.** `StrOutputParser` keeps the text content and drops the rest.

`test_chain_is_prompt_model_parser` checks that `chain.steps` is exactly those three objects, and `test_chain_returns_plain_string` checks the output is a `str`. The model still comes from `get_model()` when you pass none (`test_default_chain_uses_the_model_factory`), so the `FIELDNOTE_MODEL` switch from lesson 1 keeps working unchanged.

One detail that pays off later: the chain's **input schema is the first step's**. `chain.get_input_schema()` reports `customer_name` and `question` as required strings and `history` as optional (`test_chain_input_schema_comes_from_the_prompt`). An API layer or an agent can read that schema instead of guessing what the chain wants.

Because the chain is one Runnable, `batch` and `stream` render the same template as `invoke`: `test_invoke_batch_stream_send_the_same_prompt` checks the model saw the identical message list for all three, so testing the prompt once covers every calling style.

## The recording fake: see what the model saw

`RecordingChatModel` ([`code/fieldnote/testing.py`](code/fieldnote/testing.py)) is `GenericFakeChatModel` plus one list. Every time the model generates, it appends the messages it was given:

```python
class RecordingChatModel(GenericFakeChatModel):
    """GenericFakeChatModel that appends every message list it receives to `received`."""

    received: list[list[BaseMessage]] = Field(default_factory=list)
```

It overrides `_generate`, the method `invoke` ends up calling. `GenericFakeChatModel` builds its stream from `_generate` too, so streamed calls are recorded as well. It still replies in script order (`test_recording_model_keeps_every_call_in_order`), and `Field(default_factory=list)` gives each instance its own list (`test_recording_models_do_not_share_history`).

Now the chain test can assert on the far end of the pipe ([`code/tests/test_support_chain.py`](code/tests/test_support_chain.py)):

```python
    assert len(model.received) == 1
    assert as_pairs(model.received[0]) == as_pairs(SUPPORT_PROMPT.invoke(INPUTS).to_messages())
```

`test_model_receives_the_rendered_prompt` proves the model got exactly what the template renders, with the history in the middle and the question last. Move the placeholder below the question and this test fails, while the output-only test from the opening keeps passing.

Comparing `(type, content)` pairs instead of whole message objects is deliberate: it pins down what the model reads and ignores fields such as auto-generated message IDs that can change between runs.

## Run it

From `code/`:

```bash
python -m pytest -v
python main.py
```

**You'll know it worked when** pytest reports `29 passed` and `main.py` prints the four-message prompt followed by the parsed answer:

```text
model: GenericFakeChatModel
prompt sent to the model:
[system] You are Fieldnote, the support assistant for a developer-tools company. You are talking to Ada. Answer in at most three sentences and say plainly when you do not know.
[human] Hi, I'm Ada. Can you help me with my account?
[ai] Hello! I'm Fieldnote, your support assistant. What can I help you with today?
[human] When does my plan renew?
answer (str): Your plan renews on the 1st of each month.
```

`test_main_prints_prompt_and_answer` checks those lines exactly. The `(str)` on the last line is the parser at work: the chain's output is plain text, not an `AIMessage`.

## Takeaway

Make the prompt a template, make the chain `prompt | model | parser`, and give every chain test two assertions: the string that came out and the message list that went in. The recording fake is about fifteen lines, and you can reuse it for every chain you add after this one.
