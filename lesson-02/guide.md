# Guide: build and test the support chain

You'll end with a `support_chain` that turns a dict of variables into Fieldnote's reply text, a recording fake model, and 29 passing offline tests. Work inside `code/`, starting from a copy of the previous lesson's project.

## Step 1: Check the dependencies

Nothing new to install. `requirements.txt` stays as it was:

```text
langchain-core==1.0.0
langchain==1.0.0
pytest==8.3.3
```

`ChatPromptTemplate`, `MessagesPlaceholder`, `StrOutputParser` and the fake models all ship in `langchain-core`. Pydantic comes with it as a dependency. If you're starting fresh:

```bash
pip install -r requirements.txt
```

## Step 2: Write the persona as a template

Create `fieldnote/support.py`. The system text gets a `{customer_name}` slot:

```python
SUPPORT_SYSTEM_PROMPT = (
    "You are Fieldnote, the support assistant for a developer-tools company. "
    "You are talking to {customer_name}. "
    "Answer in at most three sentences and say plainly when you do not know."
)
```

Then the template itself: system, an optional history placeholder, and the new question last:

```python
SUPPORT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SUPPORT_SYSTEM_PROMPT),
        MessagesPlaceholder("history", optional=True),
        ("human", "{question}"),
    ]
)
```

`optional=True` lets first-turn callers leave `history` out entirely.

## Step 3: Compose the chain

In the same file, pipe the template into the model and a string parser:

```python
def build_support_chain(model: BaseChatModel | None = None) -> Runnable[dict, str]:
    """Return prompt | model | StrOutputParser: a dict of variables in, the reply text out."""
    if model is None:
        model = get_model()
    return SUPPORT_PROMPT | model | StrOutputParser()
```

The model still comes from `get_model()` in `fieldnote/models.py`, so setting `FIELDNOTE_MODEL` switches this chain to a real provider with no code change.

## Step 4: Build the recording fake

Create `fieldnote/testing.py`. Subclass `GenericFakeChatModel` and add a list field:

```python
class RecordingChatModel(GenericFakeChatModel):
    """GenericFakeChatModel that appends every message list it receives to `received`."""

    received: list[list[BaseMessage]] = Field(default_factory=list)
```

Override `_generate` to record, then hand off to the parent so scripted replies still work:

```python
        self.received.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
```

Add a small helper so tests read cleanly:

```python
def recording_model(replies: Iterable[str]) -> RecordingChatModel:
    """A recording fake that gives `replies` once each, in order."""
    return RecordingChatModel(messages=iter(list(replies)))
```

## Step 5: Test the template on its own

Create `tests/test_prompt.py`. No model is needed: the `rendered` helper invokes the template and unwraps the messages into `(type, content)` pairs. The seven tests cover the contract: declared variables, first turn, history placement, role tuples, bad history, a missing variable and braces inside a value.

```python
import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from fieldnote.support import SUPPORT_PROMPT


def rendered(inputs):
    return [(m.type, m.content) for m in SUPPORT_PROMPT.invoke(inputs).to_messages()]


def test_prompt_declares_required_and_optional_variables():
    assert SUPPORT_PROMPT.input_variables == ["customer_name", "question"]
    assert SUPPORT_PROMPT.optional_variables == ["history"]
    assert SUPPORT_PROMPT.input_types["history"] == list[AnyMessage]


def test_first_turn_renders_system_then_question():
    messages = rendered({"customer_name": "Ada", "question": "Is the API down?"})

    assert [kind for kind, _ in messages] == ["system", "human"]
    assert "You are talking to Ada." in messages[0][1]
    assert messages[1] == ("human", "Is the API down?")


def test_history_lands_between_system_and_question():
    history = [HumanMessage(content="Hi, I'm Ada."), AIMessage(content="Hello Ada!")]

    messages = rendered(
        {"customer_name": "Ada", "history": history, "question": "When does my plan renew?"}
    )

    assert messages[1:] == [
        ("human", "Hi, I'm Ada."),
        ("ai", "Hello Ada!"),
        ("human", "When does my plan renew?"),
    ]
    assert messages[0][0] == "system"


def test_history_accepts_role_tuples():
    history = [("human", "Hi, I'm Ada."), ("ai", "Hello Ada!")]

    messages = rendered({"customer_name": "Ada", "history": history, "question": "Thanks"})

    assert [kind for kind, _ in messages] == ["system", "human", "ai", "human"]


def test_history_must_be_a_list():
    with pytest.raises(ValueError, match="history"):
        SUPPORT_PROMPT.invoke(
            {"customer_name": "Ada", "history": "we spoke yesterday", "question": "Hi"}
        )


def test_missing_variable_raises_key_error():
    with pytest.raises(KeyError, match="question"):
        SUPPORT_PROMPT.invoke({"customer_name": "Ada"})


def test_values_are_not_reparsed_as_templates():
    messages = rendered({"customer_name": "Ada", "question": "Why does {customer_name} fail?"})

    assert messages[-1] == ("human", "Why does {customer_name} fail?")
```

## Step 6: Test the chain at both ends

Create `tests/test_support_chain.py`. The key test is `test_model_receives_the_rendered_prompt`: it checks the model's input, not just its output. Its second assertion says the messages the recording fake received equal what `SUPPORT_PROMPT` renders for the same inputs. The other tests check the three steps, the input schema, the `str` output, that `invoke`, `batch` and `stream` send the same prompt, batch ordering and stream chunks. The batch test passes `config={"max_concurrency": 1}` so the scripted replies are consumed in input order.

```python
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence

from fieldnote.models import DEFAULT_REPLY
from fieldnote.support import SUPPORT_PROMPT, build_support_chain
from fieldnote.testing import recording_model

INPUTS = {
    "customer_name": "Ada",
    "history": [HumanMessage(content="Hi, I'm Ada."), AIMessage(content="Hello Ada!")],
    "question": "When does my plan renew?",
}


def as_pairs(messages):
    return [(m.type, m.content) for m in messages]


def test_chain_is_prompt_model_parser():
    model = recording_model(["ok"])
    chain = build_support_chain(model)

    assert isinstance(chain, RunnableSequence)
    assert chain.steps[0] is SUPPORT_PROMPT
    assert chain.steps[1] is model
    assert isinstance(chain.steps[2], StrOutputParser)


def test_chain_input_schema_comes_from_the_prompt():
    schema = build_support_chain(recording_model([])).get_input_schema().model_json_schema()

    assert schema["required"] == ["customer_name", "question"]
    assert schema["properties"]["customer_name"]["type"] == "string"
    assert "history" in schema["properties"]


def test_chain_returns_plain_string():
    answer = build_support_chain(recording_model(["Your plan renews on the 1st."])).invoke(INPUTS)

    assert isinstance(answer, str)
    assert answer == "Your plan renews on the 1st."


def test_model_receives_the_rendered_prompt():
    model = recording_model(["Your plan renews on the 1st."])

    build_support_chain(model).invoke(INPUTS)

    assert len(model.received) == 1
    assert as_pairs(model.received[0]) == as_pairs(SUPPORT_PROMPT.invoke(INPUTS).to_messages())
    assert as_pairs(model.received[0])[1:] == [
        ("human", "Hi, I'm Ada."),
        ("ai", "Hello Ada!"),
        ("human", "When does my plan renew?"),
    ]


def test_invoke_batch_stream_send_the_same_prompt():
    model = recording_model(["one", "two", "three"])
    chain = build_support_chain(model)

    chain.invoke(INPUTS)
    chain.batch([INPUTS])
    list(chain.stream(INPUTS))

    assert len(model.received) == 3
    first, second, third = (as_pairs(call) for call in model.received)
    assert first == second == third


def test_batch_returns_one_answer_per_input_in_order():
    model = recording_model(["Plans renew monthly.", "The API is up."])
    chain = build_support_chain(model)
    questions = ["When does my plan renew?", "Is the API down?"]

    answers = chain.batch(
        [{"customer_name": "Ada", "question": q} for q in questions],
        config={"max_concurrency": 1},
    )

    assert answers == ["Plans renew monthly.", "The API is up."]
    assert [call[-1].content for call in model.received] == questions


def test_stream_yields_string_chunks_that_join_to_the_reply():
    reply = "Your plan renews on the 1st of each month."
    chunks = list(build_support_chain(recording_model([reply])).stream(INPUTS))

    assert all(isinstance(chunk, str) for chunk in chunks)
    assert len([chunk for chunk in chunks if chunk]) > 1
    assert "".join(chunks) == reply


def test_default_chain_uses_the_model_factory():
    chain = build_support_chain()

    assert isinstance(chain.steps[1], GenericFakeChatModel)
    assert chain.invoke({"customer_name": "Ada", "question": "Hello?"}) == DEFAULT_REPLY
```

Add `tests/test_testing.py` for the recording fake itself: replies in order, every call recorded, no list shared between instances.

```python
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import HumanMessage

from fieldnote.testing import RecordingChatModel, recording_model


def test_recording_model_keeps_every_call_in_order():
    model = recording_model(["first", "second"])

    assert model.invoke([HumanMessage(content="billing")]).content == "first"
    assert model.invoke([HumanMessage(content="outage")]).content == "second"

    assert isinstance(model, RecordingChatModel)
    assert isinstance(model, GenericFakeChatModel)
    assert [[m.content for m in call] for call in model.received] == [["billing"], ["outage"]]


def test_recording_models_do_not_share_history():
    a = recording_model(["x"])
    b = recording_model(["y"])

    a.invoke("only a")

    assert len(a.received) == 1
    assert b.received == []
```

## Step 7: Update the demo

Replace `main.py` so it renders the prompt for a follow-up question and then runs the chain:

```python
    for message in SUPPORT_PROMPT.invoke(DEMO_INPUTS).to_messages():
        print(f"[{message.type}] {message.content}")
    answer = build_support_chain(model).invoke(DEMO_INPUTS)
    print(f"answer ({type(answer).__name__}): {answer}")
```

Replace `tests/test_main.py` with `test_main_prints_prompt_and_answer`, which checks every printed line.

## Step 8: Run everything

```bash
python -m pytest -v
python main.py
```

Success looks like this:

- pytest ends with `29 passed`: 11 tests from the previous lesson plus 18 new ones.
- `main.py` prints `model: GenericFakeChatModel`, then `prompt sent to the model:` and four lines `[system]`, `[human]`, `[ai]`, `[human] When does my plan renew?`, then `answer (str): Your plan renews on the 1st of each month.`
