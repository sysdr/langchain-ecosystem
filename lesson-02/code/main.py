"""Demo: render the support prompt for a follow-up question, then run the whole chain."""

from langchain_core.messages import AIMessage, HumanMessage

from fieldnote.models import DEFAULT_REPLY, get_model
from fieldnote.support import SUPPORT_PROMPT, build_support_chain

DEMO_INPUTS = {
    "customer_name": "Ada",
    "history": [
        HumanMessage(content="Hi, I'm Ada. Can you help me with my account?"),
        AIMessage(content=DEFAULT_REPLY),
    ],
    "question": "When does my plan renew?",
}

DEMO_REPLY = "Your plan renews on the 1st of each month."


def main() -> None:
    model = get_model([DEMO_REPLY])
    print(f"model: {type(model).__name__}")
    print("prompt sent to the model:")
    for message in SUPPORT_PROMPT.invoke(DEMO_INPUTS).to_messages():
        print(f"[{message.type}] {message.content}")
    answer = build_support_chain(model).invoke(DEMO_INPUTS)
    print(f"answer ({type(answer).__name__}): {answer}")


if __name__ == "__main__":
    main()
