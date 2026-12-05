"""Conversation memory and the LangChain message-history wrapper."""

from typing import Any

from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.runnables import Runnable
from langchain_core.runnables.history import RunnableWithMessageHistory

from .prompts import create_chat_prompt


# Each key is a session ID. Histories are intentionally in memory for this assignment.
_session_histories: dict[str, BaseChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Return the history for one session, creating it on first use."""
    if session_id not in _session_histories:
        _session_histories[session_id] = InMemoryChatMessageHistory()
    return _session_histories[session_id]


def clear_session_history(session_id: str) -> None:
    """Delete one session's messages so the next turn starts fresh."""
    _session_histories.pop(session_id, None)


def build_conversation_chain(llm: Any) -> Runnable:
    """Build an LCEL prompt/model chain with per-session message history."""
    prompt = create_chat_prompt()
    chain = prompt | llm
    return RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

