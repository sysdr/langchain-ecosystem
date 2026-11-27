"""Test doubles: a scripted fake chat model that remembers exactly what it was sent."""

from collections.abc import Iterable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field


class RecordingChatModel(GenericFakeChatModel):
    """GenericFakeChatModel that appends every message list it receives to `received`."""

    received: list[list[BaseMessage]] = Field(default_factory=list)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.received.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def recording_model(replies: Iterable[str]) -> RecordingChatModel:
    """A recording fake that gives `replies` once each, in order."""
    return RecordingChatModel(messages=iter(list(replies)))


class ToolCallingFakeModel(RecordingChatModel):
    """RecordingChatModel that accepts bind_tools, so with_structured_output works offline.

    It records the tool schemas it was bound to in `bound_tools`. Whether a reply is a
    tool call or plain text is up to the script, exactly like a real model's choice.
    """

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


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    """An AIMessage whose only content is one tool call, as a provider returns it."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def scripted_model(replies: Iterable[AIMessage | str]) -> ToolCallingFakeModel:
    """A tool-capable recording fake that gives `replies` (tool calls or text) once each, in order."""
    return ToolCallingFakeModel(messages=iter(list(replies)))
