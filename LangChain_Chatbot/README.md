# OS3 L1-01 – LangChain-Based Conversational Chatbot

## 1. Introduction

This project is a beginner-friendly command-line conversational chatbot built with Python, LangChain, and Google's Gemini API. It accepts multiple turns, remembers messages within a session, and keeps different session IDs isolated.

## 2. Objectives

- Connect Gemini through LangChain's `ChatGoogleGenerativeAI`.
- Use a clear prompt template and modern LCEL composition.
- Remember user and assistant messages across turns.
- Support independent in-memory conversation sessions.
- Handle configuration, empty input, API, connection, and unexpected errors clearly.

## 3. Technologies

- Python 3.10+
- LangChain and LangChain Core
- `langchain-google-genai`
- Google Gemini API
- `python-dotenv`
- Python `logging`

## 4. Folder structure

```text
OS3_L1_01_LangChain_Chatbot/
├── chatbot/
│   ├── __init__.py
│   ├── config.py
│   ├── prompts.py
│   ├── memory.py
│   └── main.py
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 5. Installation

In the VS Code terminal, from the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` for the current terminal, or activate the environment using the VS Code Python interpreter picker.

## 6. Gemini API key configuration

1. Create a Gemini API key at <https://aistudio.google.com/app/apikey>.
2. Copy `.env.example` to `.env` if `.env` does not exist.
3. Set `GOOGLE_API_KEY` in `.env` to the real key.
4. Do not commit `.env`; it is excluded by `.gitignore`.

The application uses `os.getenv()` after `python-dotenv` loads the file. No key is hardcoded in the source.

## 7. Run the application

```powershell
python -m chatbot.main
```

Enter a session ID. Press Enter to use `default`. Type a question continuously. Use `clear` to reset that session and `exit` (or `quit`) to stop.

## 8. How memory works

`memory.py` stores an `InMemoryChatMessageHistory` in a dictionary keyed by session ID. `RunnableWithMessageHistory` automatically adds each human input and AI response to the selected history. Every invocation supplies the session ID through LangChain's `configurable` configuration. Consequently, `alice` and `bob` have separate histories. Memory is process-local and is lost when the application stops.

## 9. Architecture

`config.py` handles environment configuration. `prompts.py` owns the system behavior and message layout. `memory.py` combines the prompt and Gemini model using LCEL (`prompt | llm`) and adds per-session history. `main.py` owns the terminal loop, commands, validation, and user-friendly error messages.

## 10. Sample interaction

```text
Welcome to the LangChain Gemini chatbot!
Session ID (press Enter for 'default'): dhan
You: My name is Dhanaraj.
AI: Nice to meet you, Dhanaraj!
You: What is my name?
AI: Your name is Dhanaraj.
You: clear
Conversation history cleared.
You: What is my name?
AI: I do not know your name yet.
```

## 11. Error handling

- Missing key: startup stops with instructions to configure `.env`.
- Invalid key, quota, connection failures, and other provider errors: the request is logged and a simple retry/configuration message is displayed.
- Empty messages: rejected without calling Gemini.
- `exit`, `quit`, EOF, and Ctrl+C: end the application cleanly.
- `clear`: removes only the selected session's in-memory history.

## 12. Design decisions and limitations

The solution uses only an in-memory dictionary because persistence and a database are outside this assignment. It is intentionally modular without adding a web framework or unnecessary abstractions. A production system would add authentication, persistent storage, retries/backoff, rate-limit handling, structured observability, and stronger exception classification. Gemini responses still require a valid API key and network access; the application does not use fake responses.

## 13. Verification checklist

- [x] Gemini integrated through `ChatGoogleGenerativeAI`.
- [x] Key loaded from `.env` with `os.getenv()`.
- [x] `ChatPromptTemplate` and LCEL used.
- [x] `RunnableWithMessageHistory` and `InMemoryChatMessageHistory` used.
- [x] Multiple isolated sessions supported.
- [x] Empty input, exit, clear, missing key, and API failures handled.
- [x] Beginner-friendly CLI and documentation included.

