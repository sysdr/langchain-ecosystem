# Lesson 3 summary: Structured Output with Pydantic

**Concept.** A Pydantic model is the contract for machine-read output. `Literal` fields make closed sets, and the docstring and `Field(description=...)` text go to the model. There are two ways to get the object back:
- **Tool calling** (`model.with_structured_output(Schema)`): binds the schema as a tool and validates the call's arguments. It needs `bind_tools`, otherwise `NotImplementedError`. A prose reply with no tool call returns **`None`** silently, and bad arguments raise a Pydantic `ValidationError`.
- **JSON text** (`PydanticOutputParser`): schema in the prompt through `get_format_instructions()`. Every failure raises `OutputParserException` (`__cause__` is the `ValidationError` for schema errors). Markdown fences are accepted, and truncated JSON is auto-closed and can pass, so check the stop reason.

**Built (`code/`).**
- `fieldnote/triage.py`: `TriageDecision` (category: billing/bug/outage/account/how_to; urgency: low/normal/high/critical; summary: str), `TRIAGE_PROMPT` (system + `{ticket}`), `build_triage_chain(model=None)` = prompt | `with_structured_output` | `require_decision` (None becomes an `OutputParserException`), `TRIAGE_PARSER`, `JSON_TRIAGE_PROMPT` (format instructions as a partial), `describe_problem(error)`, `parse_with_one_retry(model, messages)` (on failure, resend with the bad reply and a repair message, once), and `build_json_triage_chain(model=None)`. Input `{"ticket": str}`, output `TriageDecision`.
- `fieldnote/testing.py`: `ToolCallingFakeModel` (a `RecordingChatModel` with `bind_tools` that records `bound_tools`), `tool_call(name, args)`, and `scripted_model(replies)` for mixed tool-call and text scripts.
- `main.py`: a tool-call triage and a JSON triage that needs one repair.
- 19 new tests (47 in total).

**Key rules carried forward.** Use `scripted_model` for anything that calls `bind_tools`. Guard `with_structured_output` against `None`. Catch `OutputParserException` and retry once at most. Tests assert the second call's messages.

**Versions.** Python 3.12, langchain-core 1.0.0, langchain 1.0.0, pytest 8.3.3.
