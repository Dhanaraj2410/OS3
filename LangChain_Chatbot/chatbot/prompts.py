"""Prompt templates used by the chatbot."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


SYSTEM_PROMPT = """You are a helpful, friendly conversational assistant.
Answer clearly and accurately in a beginner-friendly style.
Use the conversation history to understand follow-up questions and remembered facts.
If you are unsure, say so instead of inventing information.
Keep responses concise unless the user asks for more detail.
"""


def create_chat_prompt() -> ChatPromptTemplate:
    """Create the prompt containing instructions, history, and the new question."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ]
    )

