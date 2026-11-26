import main
from fieldnote.greeting import SYSTEM_PROMPT
from fieldnote.models import DEFAULT_REPLY


def test_main_prints_transcript(capsys):
    main.main()
    lines = capsys.readouterr().out.splitlines()

    assert lines == [
        "model: GenericFakeChatModel",
        f"[system] {SYSTEM_PROMPT}",
        "[human] Hi, I'm Ada. Can you help me with my account?",
        f"[ai] {DEFAULT_REPLY}",
    ]
