# Lesson 2 summary: Prompt Templates and Runnable Composition

**Concept.** A `ChatPromptTemplate` is a function from a dict to a message list. `MessagesPlaceholder("history", optional=True)` splices earlier messages (objects or `(role, content)` tuples) between the system message and the new question. Values are inserted verbatim and never re-parsed as templates. A missing required variable raises `KeyError`; a non-list history raises `ValueError`. `prompt | model | StrOutputParser()` builds a `RunnableSequence` whose input schema is the prompt's. `invoke`, `batch` and `stream` run the same steps on the same input and send the same prompt; `batch` returns answers in input order and `stream` yields `str` chunks that join into the reply.

**Built (`code/`).**
- `fieldnote/support.py`: `SUPPORT_SYSTEM_PROMPT` (Fieldnote persona with `{customer_name}`), `SUPPORT_PROMPT` (system, optional `history` placeholder, human `{question}`), and `build_support_chain(model=None)` returning `SUPPORT_PROMPT | model | StrOutputParser()`, with the model from `get_model()` by default. Inputs: `customer_name`, `question`, optional `history`. Output: `str`.
- `fieldnote/testing.py`: `RecordingChatModel`, a `GenericFakeChatModel` subclass whose `_generate` appends each message list to `received` (per-instance list, covers stream too), and `recording_model(replies)`.
- `main.py`: prints the model class, `prompt sent to the model:`, the four rendered messages and `answer (str): ...`.
- 18 new tests (29 total) on the rendered prompt, the chain's steps and schema, the parsed string, and invoke/batch/stream.

**Key rules carried forward.** Every chain test asserts both the output and the messages the model received (compare `(type, content)` pairs). Chains take a `BaseChatModel` and default to `get_model()`.

**Versions.** Python 3.12, langchain-core 1.0.0, langchain 1.0.0, pytest 8.3.3.
