
"""Application configuration loaded from environment variables."""

import os
from dotenv import load_dotenv

# Load values from a local .env file
load_dotenv()


def get_google_api_key() -> str:
    """Return the Gemini API key."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Add your Gemini API key to .env."
        )

    return api_key


def get_model_name() -> str:
    """Return the configured Gemini model name."""
    return os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    ).strip() or "gemini-3.5-flash-lite"
