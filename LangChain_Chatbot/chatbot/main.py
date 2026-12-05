"""Command-line entry point for the LangChain Gemini chatbot."""

import logging
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from .config import get_google_api_key, get_model_name
from .memory import build_conversation_chain, clear_session_history


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def create_llm() -> ChatGoogleGenerativeAI:
    """Create the Gemini chat model using the key from the environment."""
    return ChatGoogleGenerativeAI(
        model=get_model_name(),
        google_api_key=get_google_api_key(),
        temperature=0.2,
    )


def response_text(response: Any) -> str:
    """Extract normal text from a LangChain AIMessage."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    return str(content)


def get_user_message() -> str:
    """Read and normalize one user message."""
    return input("You: ").strip()


def run_chatbot() -> None:
    """Run the interactive terminal chatbot."""
    print("Welcome to the LangChain Gemini chatbot!")
    print("Type 'exit' to stop or 'clear' to erase the current session history.\n")

    try:
        llm = create_llm()
        conversation = build_conversation_chain(llm)
    except RuntimeError as error:
        print(f"Configuration error: {error}")
        return
    except Exception as error:
        logger.exception("Could not initialize Gemini.")
        print(f"Could not start the chatbot: {error}")
        return

    session_id = input("Session ID (press Enter for 'default'): ").strip() or "default"
    print(f"Using session '{session_id}'.\n")

    while True:
        try:
            user_message = get_user_message()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return

        if not user_message:
            print("Please enter a message (or type 'exit' to stop).")
            continue
        if user_message.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return
        if user_message.lower() == "clear":
            clear_session_history(session_id)
            print("Conversation history cleared.\n")
            continue

        try:
            result = conversation.invoke(
                {"input": user_message},
                config={"configurable": {"session_id": session_id}},
            )
            print(f"AI: {response_text(result)}\n")
        except Exception as error:
            # Providers can report invalid keys, network failures, quota errors, and
            # other API problems through different exception types. Keep the CLI simple.
            logger.exception("Gemini request failed.")
            print(f"I could not complete that request. Please check your API key and connection. ({error})\n")


if __name__ == "__main__":
    run_chatbot()

