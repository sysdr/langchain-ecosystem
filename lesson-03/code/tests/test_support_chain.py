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
