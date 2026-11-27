# Day 3: Structured Output with Pydantic

Yesterday's support chain ends in a string, which is right for a reply a person reads. Triage is different. A router reads the result and picks a queue, so "Sounds like billing, pretty urgent!" is useless to it. It needs `category="billing"` and `urgency="high"`, from a fixed list, every time.

Today Fieldnote gets a triage step that returns a validated Pydantic object. You'll build it two ways, tool calling and JSON text, and learn how each one breaks. Then you'll add the one-retry repair step that production pipelines use when a model's output doesn't fit the schema.

Versions used: Python 3.12, `langchain-core` 1.0.0, `langchain` 1.0.0, `pytest` 8.3.3, with Pydantic 2 installed as a dependency of `langchain-core`.

## The schema is the contract, and part of the prompt

`TriageDecision` lives in [`code/fieldnote/triage.py`](code/fieldnote/triage.py):

```python
class TriageDecision(BaseModel):
    """Fieldnote's triage decision for one support ticket."""

    category: Literal["billing", "bug", "outage", "account", "how_to"] = Field(
        description="Which team owns the ticket."
    )
```

`urgency` follows the same pattern with `"low"`, `"normal"`, `"high"` and `"critical"`, and `summary` is a plain `str`. Two choices here do most of the work:

- **`Literal` makes a closed set.** A model that answers `"urgent"` gets rejected instead of creating a queue nobody watches. `test_decision_rejects_value_outside_the_enum` checks that Pydantic names `urgency` as the bad field, and `test_schema_has_closed_choices_and_three_required_fields` pins the enums and the three required fields.
- **Docstrings and `description`s go to the model.** They become the tool's description and each argument's description. The urgency rubric ("high: blocked with no workaround") sits on the field, so the model reads it right next to the value it's choosing.

## Path 1: tool calling with `with_structured_output`

**Tool calling** is a provider feature: you describe a function with a JSON schema, and the model can reply with a structured "call" (a name plus arguments) instead of text. `with_structured_output` uses it to get data back. It binds your schema as the only tool, then parses the call's arguments into your class.

{{diagram:triage-paths}}

```python
def build_triage_chain(model: BaseChatModel | None = None) -> Runnable[dict, TriageDecision]:
    """Tool-calling path: the schema is bound as a tool and the tool call's arguments are validated."""
    if model is None:
        model = get_model()
    return TRIAGE_PROMPT | model.with_structured_output(TriageDecision) | require_decision
```

`test_schema_is_bound_to_the_model_as_a_tool` reads what the model was given: one tool named `TriageDecision`, the docstring as its description, the enum values and the field descriptions. When the model's reply carries a tool call with valid arguments, the chain returns a `TriageDecision` instance whose fields are those arguments (`test_tool_call_becomes_a_triage_decision`). The model receives the plain system-plus-ticket prompt, with no schema text in it (`test_triage_prompt_reaches_the_model`). The schema travels separately, as the tool definition.

### How tool calling fails

| What happens | What you get (langchain-core 1.0.0) | Test |
|---|---|---|
| The model class has no `bind_tools` | `NotImplementedError` when you build the chain | `test_model_without_bind_tools_cannot_build_the_chain` |
| The model answers in prose and calls no tool | `with_structured_output` returns **`None`**, no error | `test_plain_text_reply_makes_with_structured_output_return_none` |
| The tool arguments break the schema | a Pydantic `ValidationError`, raised after a single model call | `test_tool_call_outside_the_enum_raises_validation_error_without_retry` |

The middle row is the dangerous one. A `None` slips through code that only checks for exceptions, and the ticket lands nowhere. That's why the chain ends with `require_decision`, which turns `None` into an `OutputParserException` (`test_triage_chain_turns_a_missing_tool_call_into_an_error`):

```python
    if decision is None:
        raise OutputParserException("The model replied without calling the TriageDecision tool.")
```

A provider schema is usually guidance, not a guarantee. Unless the provider has a strict mode that constrains generation (OpenAI's `strict=True` is one), a model can still return arguments that break it. Pydantic is your enforcement.

## Path 2: JSON text with `PydanticOutputParser`

Some models have no tool calling, or produce better results when asked for JSON directly. On the second path the schema goes into the **prompt** instead, and the parser reads the reply's text:

```python
JSON_TRIAGE_PROMPT = ChatPromptTemplate.from_messages(
    [("system", TRIAGE_SYSTEM_PROMPT + "\n\n{format_instructions}"), ("human", "{ticket}")]
).partial(format_instructions=TRIAGE_PARSER.get_format_instructions())
```

`get_format_instructions()` writes the JSON schema into the system message, enums included. `.partial` fills it once, so callers still pass only `ticket` (`test_json_prompt_carries_the_schema_as_format_instructions`). A clean JSON reply parses on the first call (`test_valid_json_reply_parses_on_the_first_call`).

`PydanticOutputParser` parses in two stages, JSON first and the schema second, and it has three behaviours worth knowing:

- **Markdown fences are fine.** A reply wrapped in a fenced `json` block parses without a retry (`test_json_inside_a_markdown_fence_is_accepted`).
- **Every failure becomes `OutputParserException`.** A schema violation still carries the Pydantic `ValidationError` as its `__cause__` (`test_parser_wraps_validation_error_in_output_parser_exception`). So catch `OutputParserException`, not `ValidationError`.
- **Truncated JSON can pass.** The JSON stage closes an unfinished string and object for you. A reply cut off by a token limit becomes `summary="Dashboard ret"`, valid and wrong, with no error (`test_truncated_json_is_completed_silently`). Before you trust a parse, check the reply's stop reason in `response_metadata` (`finish_reason: "length"` on OpenAI, `stop_reason: "max_tokens"` on Anthropic).

## The one-retry repair step

When a parse fails, the cheapest fix is to show the model its own mistake. `parse_with_one_retry` resends the conversation with the bad reply and the exact error appended:

```python
    reply = model.invoke(messages)
    try:
        return parser.invoke(reply)
    except OutputParserException as error:
        repair = HumanMessage(content=REPAIR_PROMPT.format(problem=describe_problem(error)))
        second_reply = model.invoke([*messages, reply, repair])
        return parser.invoke(second_reply)
```

`describe_problem` turns the Pydantic error into one line per field, such as `urgency: Input should be 'low', 'normal', 'high' or 'critical'`, so the model gets the allowed values instead of a stack trace. The tests prove the shape of the second call:

- With an out-of-enum reply, the second call contains the original prompt, then the bad reply as an `ai` message, then the repair message naming `urgency` (`test_out_of_enum_json_is_re_prompted_once_with_the_error`).
- With prose instead of JSON, the repair message says `it was not valid JSON` (`test_malformed_json_is_re_prompted_once`).
- With two bad replies in a row, the second `OutputParserException` reaches the caller after exactly two model calls, even though a good reply was scripted third (`test_second_bad_reply_raises_after_exactly_one_retry`).

Why stop at one retry? A model that fails twice on the same ticket usually has a reason, such as an ambiguous ticket or a schema the model doesn't follow. A third call rarely changes the result, and it adds another full model round trip to tickets that are already the slowest. Let the error surface, and send that ticket to a human queue.

## Which path, and when it breaks

| | Tool calling | JSON text |
|---|---|---|
| Where the schema goes | the tool definition | the system prompt |
| Needs from the model | `bind_tools` support | nothing beyond text |
| Model ignores the format | silent `None` (guard it) | `OutputParserException` |
| Value outside the enum | `ValidationError` | `OutputParserException` wrapping `ValidationError` |
| Reply cut off by token limit | depends on how the provider ends the tool call | may parse silently into a truncated value |

Use tool calling when the provider supports it. It keeps the schema out of your prompt text and gets better adherence from models trained for it. Keep the JSON path as the fallback for models without tools. In both cases, Pydantic makes the final decision.

## A fake that can call tools

`GenericFakeChatModel` has no `bind_tools`, which is why the default `build_triage_chain()` fails offline. `ToolCallingFakeModel` in [`code/fieldnote/testing.py`](code/fieldnote/testing.py) extends lesson 2's recorder with a `bind_tools` that records the schemas it receives. Its scripted replies can be tool calls built with `tool_call(name, args)` or plain strings (`test_tool_calling_fake_binds_tools_and_replays_tool_calls_or_text`). The script decides whether the model "obeys", so every failure row above has a test.

## Run it

From `code/`:

```bash
python -m pytest -v
python main.py
```

**You'll know it worked when** pytest reports `47 passed` and `main.py` prints:

```text
model: ToolCallingFakeModel
tool calling -> TriageDecision: category=billing urgency=high summary=Customer was charged twice for the November invoice and wants one refunded.
json text, first reply: {"category": "outage", "urgency": "urgent", "summary": "Dashboard returns 502 for all users."}
repair prompt: Your last reply could not be used: urgency: Input should be 'low', 'normal', 'high' or 'critical'. Reply again with only the JSON object, no other text.
json text -> TriageDecision: category=outage urgency=critical summary=Dashboard returns 502 for all users.
model calls on the json path: 2
```

`test_main_triages_by_tool_call_and_by_json_with_one_retry` checks these lines. The last line is the retry in action: one bad reply, one repair, two calls.

## Takeaway

Put the rules in a Pydantic model with `Literal` fields and descriptions, and let it make the final call. On the tool path, guard against the silent `None`. On the JSON path, catch `OutputParserException`, retry once with the exact error, and check the stop reason before you trust the parse. Then write one scripted-fake test for each way the model can break the format.
