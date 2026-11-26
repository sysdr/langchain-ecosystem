"""Demo: print the model in use and the full message transcript of one greeting."""

from fieldnote.greeting import build_greeting, greet
from fieldnote.models import get_model


def main() -> None:
    model = get_model()
    print(f"model: {type(model).__name__}")
    reply = greet("Ada", model=model)
    for message in [*build_greeting("Ada"), reply]:
        print(f"[{message.type}] {message.content}")


if __name__ == "__main__":
    main()
