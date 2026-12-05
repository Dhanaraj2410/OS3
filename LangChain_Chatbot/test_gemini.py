"""Small standalone check for the configured Gemini API connection."""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("API key not found!")
    raise SystemExit(1)

print("API key loaded successfully!")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0.7,
)

try:
    response = llm.invoke("Say hello in simple English.")
    print("\nGemini Response:")
    print(response.content)
    print("\nSUCCESS: Gemini API is working!")
except Exception as error:
    print(f"\nAPI Error: {error}")
    raise SystemExit(1)

