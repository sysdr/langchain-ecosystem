import main


def test_main_triages_by_tool_call_and_by_json_with_one_retry(capsys):
    main.main()
    lines = capsys.readouterr().out.splitlines()

    assert len(lines) == 6
    assert lines[0] == "model: ToolCallingFakeModel"
    assert lines[1] == (
        "tool calling -> TriageDecision: category=billing urgency=high "
        "summary=Customer was charged twice for the November invoice and wants one refunded."
    )
    assert lines[2] == f"json text, first reply: {main.BAD_JSON}"
    assert lines[3].startswith("repair prompt: Your last reply could not be used: urgency: Input should be")
    assert lines[4] == (
        "json text -> TriageDecision: category=outage urgency=critical "
        "summary=Dashboard returns 502 for all users."
    )
    assert lines[5] == "model calls on the json path: 2"
