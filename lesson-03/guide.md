# Guide: build and test the triage step

You'll end with `fieldnote/triage.py`, which turns a support ticket into a validated `TriageDecision` by tool call or by JSON text, a fake model that can emit tool calls, and 47 passing offline tests. Work inside `code/`, starting from a copy of the previous lesson's project.

## Step 1: Check the dependencies

Nothing new to install. `requirements.txt` stays as it was:

```text
langchain-core==1.0.0
langchain==1.0.0
pytest==8.3.3
```

Pydantic, `PydanticOutputParser` and `with_structured_output` all come with `langchain-core`. If you're starting fresh:

```bash
pip install -r requirements.txt
```

## Step 2: Define the schema

Create `fieldnote/triage.py` and start with the model. Each field is a `Literal` (a closed set) or a `str`, and each has a `description` that the model will read:

```python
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
```

## Step 3: The tool-calling chain

In the same file, add the prompt and the chain. `require_decision` catches the case where the model replies in prose and `with_structured_output` hands back `None`:

```python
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
```

`TRIAGE_PROMPT` is a system message plus a human `{ticket}` message. A plain function after `|` is wrapped as a runnable automatically.

## Step 4: The JSON-text chain with one retry

Add the parser, the JSON prompt and the repair message:

```python
TRIAGE_PARSER = PydanticOutputParser(pydantic_object=TriageDecision)

JSON_TRIAGE_PROMPT = ChatPromptTemplate.from_messages(
    [("system", TRIAGE_SYSTEM_PROMPT + "\n\n{format_instructions}"), ("human", "{ticket}")]
).partial(format_instructions=TRIAGE_PARSER.get_format_instructions())

REPAIR_PROMPT = "Your last reply could not be used: {problem}. Reply again with only the JSON object, no other text."
```

`describe_problem` turns a rejection into a short reason. It lists each failing field for a schema error, or says the reply was not JSON:

```python
def describe_problem(error: Exception) -> str:
    """A short, model-readable reason why a reply was rejected."""
    cause = error if isinstance(error, ValidationError) else error.__cause__
    if isinstance(cause, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in cause.errors()
        )
    return "it was not valid JSON"
```

The retry step calls the model, and if parsing fails it resends the conversation with the bad reply and the repair message. It does this once only:

```python
    reply = model.invoke(messages)
    try:
        return parser.invoke(reply)
    except OutputParserException as error:
        repair = HumanMessage(content=REPAIR_PROMPT.format(problem=describe_problem(error)))
        second_reply = model.invoke([*messages, reply, repair])
        return parser.invoke(second_reply)
```

`build_json_triage_chain(model)` wraps it in a `RunnableLambda` named `json_triage`, so it is invoked with `{"ticket": ...}` like the tool chain.

## Step 5: A fake that can call tools

Open `fieldnote/testing.py` and add a subclass of lesson 2's `RecordingChatModel`. `with_structured_output` needs `bind_tools`, so this fake provides one and records what it was given:

```python
    bound_tools: list[dict] = Field(default_factory=list)

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable:
        formatted = [convert_to_openai_tool(tool) for tool in tools]
        self.bound_tools.extend(formatted)
        return self.bind(tools=formatted, tool_choice=tool_choice, **kwargs)
```

Add two helpers. `tool_call` builds a reply that is a tool call, and `scripted_model` mixes tool calls and plain text in one script:

```python
def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    """An AIMessage whose only content is one tool call, as a provider returns it."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def scripted_model(replies: Iterable[AIMessage | str]) -> ToolCallingFakeModel:
    """A tool-capable recording fake that gives `replies` (tool calls or text) once each, in order."""
    return ToolCallingFakeModel(messages=iter(list(replies)))
```

Append `test_tool_calling_fake_binds_tools_and_replays_tool_calls_or_text` to `tests/test_testing.py`.

## Step 6: Test the tool-calling path

Create `tests/test_triage.py` with nine tests: the schema's enums and required fields, a direct enum rejection, the tool schema the model received, a valid tool call, the prompt sent, out-of-enum arguments, a prose reply returning `None`, `require_decision` raising, and the default fake failing to build. The out-of-enum test scripts a good reply second, to prove the tool path does not retry:

```python
def test_tool_call_outside_the_enum_raises_validation_error_without_retry():
    bad_args = {**VALID_ARGS, "urgency": "urgent"}
    model = scripted_model([tool_call("TriageDecision", bad_args), tool_call("TriageDecision", VALID_ARGS)])

    with pytest.raises(ValidationError):
        build_triage_chain(model).invoke({"ticket": TICKET})

    assert len(model.received) == 1
```

```python
def test_plain_text_reply_makes_with_structured_output_return_none():
    model = scripted_model(["This is a billing problem, fairly urgent."])

    result = model.with_structured_output(TriageDecision).invoke(TICKET)

    assert result is None
```

## Step 7: Test the JSON path

Create `tests/test_json_triage.py` with eight tests: format instructions in the prompt, a valid reply, a fenced reply, the wrapped `ValidationError`, the out-of-enum retry, the prose retry, a second failure and truncated JSON. The retry test checks the whole second call, not just the final result:

```python
def test_out_of_enum_json_is_re_prompted_once_with_the_error():
    model = scripted_model([OUT_OF_ENUM_JSON, GOOD_JSON])

    decision = build_json_triage_chain(model).invoke({"ticket": TICKET})

    assert decision.urgency == "critical"
    assert len(model.received) == 2
    first, second = model.received
    assert as_pairs(second[: len(first)]) == as_pairs(first)
    assert as_pairs(second[len(first) : len(first) + 1]) == [("ai", OUT_OF_ENUM_JSON)]
    repair = second[-1]
    assert repair.type == "human"
    assert repair.content.startswith("Your last reply could not be used: urgency: Input should be")
    assert len(second) == len(first) + 2
```

The truncation test shows a parse that succeeds when it shouldn't:

```python
def test_truncated_json_is_completed_silently():
    truncated = '{"category": "outage", "urgency": "critical", "summary": "Dashboard ret'
    model = scripted_model([truncated])

    decision = build_json_triage_chain(model).invoke({"ticket": TICKET})

    assert decision.summary == "Dashboard ret"
    assert len(model.received) == 1
```

## Step 8: Update the demo

Replace `main.py`. It triages one ticket through a tool call, then one through JSON text whose first reply has `"urgency": "urgent"`:

```python
    json_model = scripted_model([BAD_JSON, GOOD_JSON])
    decision = build_json_triage_chain(json_model).invoke({"ticket": OUTAGE_TICKET})
    print(f"json text, first reply: {BAD_JSON}")
    print(f"repair prompt: {json_model.received[-1][-1].content}")
    print(f"json text -> {type(decision).__name__}: {show(decision)}")
    print(f"model calls on the json path: {len(json_model.received)}")
```

Replace `tests/test_main.py` with `test_main_triages_by_tool_call_and_by_json_with_one_retry`, which checks all six printed lines.

## Step 9: Run everything

```bash
python -m pytest -v
python main.py
```

Success looks like this:

- pytest ends with `47 passed`. That's 28 tests kept from the previous lesson (its `test_main.py` was replaced) plus 19 new ones: 9 in `test_triage.py`, 8 in `test_json_triage.py`, 1 in `test_testing.py` and 1 in `test_main.py`.
- `main.py` prints `model: ToolCallingFakeModel`, a `tool calling -> TriageDecision: category=billing urgency=high ...` line, the rejected first JSON reply, the repair prompt naming `urgency`, `json text -> TriageDecision: category=outage urgency=critical ...` and `model calls on the json path: 2`.
