"""CLI entry point.

    python main.py ingest            # build the vector index from DOCS_DIR
    python main.py chat              # interactive multi-turn chat
    python main.py ask "question"    # one-shot question
"""
import argparse
import logging
import sys

from chatbot import RAGChatbot, RAGResponse
from ingest import build_index


def show(resp: RAGResponse, verbose: bool) -> None:
    print(f"\nBot: {resp.answer}")
    if resp.sources:
        print("\nSources:")
        for i, s in enumerate(resp.sources, 1):
            page = f", p.{s['page']}" if s["page"] else ""
            print(f"  [{i}] {s['source']}{page}  (relevance {s['score']})")
            if verbose:
                print(f"      {s['snippet']}")
    if verbose:
        print(f"\n(retrieval query: {resp.standalone_question})")


def chat_loop(bot: RAGChatbot, verbose: bool) -> None:
    print("RAG chatbot ready. Commands: /reset  /exit")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q == "/exit":
            break
        if q == "/reset":
            bot.reset()
            print("Conversation cleared.")
            continue
        try:
            show(bot.ask(q), verbose)
        except Exception as exc:
            print(f"Error: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG chatbot")
    parser.add_argument("command", choices=["ingest", "chat", "ask"])
    parser.add_argument("question", nargs="?")
    parser.add_argument("-v", "--verbose", action="store_true", help="show snippets and rewritten query")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        if args.command == "ingest":
            print(f"Indexed {build_index()} chunks.")
        elif args.command == "ask":
            if not args.question:
                parser.error("'ask' needs a question")
            show(RAGChatbot().ask(args.question), args.verbose)
        else:
            chat_loop(RAGChatbot(), args.verbose)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
