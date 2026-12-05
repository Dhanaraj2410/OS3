"""Application configuration loaded from environment variables."""

import os

from dotenv import load_dotenv


# Load values from a local .env file, if one exists.
load_dotenv()


def get_google_api_key() -> str:
    """Return the Gemini API key or raise a clear configuration error."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Copy .env.example to .env and add your Gemini API key."
        )
    return api_key


def get_model_name() -> str:
    """Return the configured Gemini model name."""
    return os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"

