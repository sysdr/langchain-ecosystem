import main
from fieldnote.models import DEFAULT_REPLY


def test_main_prints_prompt_and_answer(capsys):
    main.main()
    lines = capsys.readouterr().out.splitlines()

    assert lines == [
        "model: GenericFakeChatModel",
        "prompt sent to the model:",
        "[system] You are Fieldnote, the support assistant for a developer-tools company. "
        "You are talking to Ada. "
        "Answer in at most three sentences and say plainly when you do not know.",
        "[human] Hi, I'm Ada. Can you help me with my account?",
        f"[ai] {DEFAULT_REPLY}",
        "[human] When does my plan renew?",
        "answer (str): Your plan renews on the 1st of each month.",
    ]
