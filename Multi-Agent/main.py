"""CLI.

    python main.py ingest                      # build document index
    python main.py chat [--user alice]         # multi-turn chat; traces shown with -v
    python main.py ask "question" [-v]         # single question
    python main.py diagram                     # print the graph as a Mermaid diagram
"""
import argparse
import logging
import sys
import uuid

from graph import RAGGraph
from ingest import build_index


def show(state: dict, verbose: bool) -> None:
    print(f"\nBot: {state['answer']}")
    for i, c in enumerate(state.get("relevant", []), 1):
        page = f", p.{c['page']}" if c.get("page") else ""
        print(f"  [{i}] {c['source']}{page} (score {c['score']})")


def run_turn(rag: RAGGraph, q: str, user: str, thread: str, verbose: bool) -> None:
    on_step = (lambda node, line: print(f"  · {line}")) if verbose else None
    show(rag.run(q, user_id=user, thread_id=thread, on_step=on_step), verbose)


def main() -> int:
    p = argparse.ArgumentParser(description="LangGraph RAG with vector memory")
    p.add_argument(
        "command",
        choices=["ingest", "chat", "ask", "workflow", "diagram"],
        help="workflow runs the Planner, Research, Executor, and Reviewer agents",
    )
    p.add_argument("question", nargs="?")
    p.add_argument("--user", default="default", help="user id (scopes long-term memory)")
    p.add_argument("--thread", default=None, help="thread id (scopes short-term history)")
    p.add_argument("-v", "--verbose", action="store_true", help="print node-by-node retrieval trace")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    try:
        if args.command == "ingest":
            logging.getLogger().setLevel(logging.INFO)
            print(f"Indexed {build_index()} chunks.")
            return 0
        if args.command == "workflow":
            if not args.question:
                p.error("'workflow' needs a task")
            from coordinator.multi_agent import MultiAgentCoordinator

            coordinator = MultiAgentCoordinator()
            result = coordinator.run(args.question, on_step=lambda line: print(f"  · {line}"))
            if result.get("error"):
                print(f"\nError: {result['answer']}", file=sys.stderr)
                return 1
            print(f"\nBot: {result['answer']}")
            if result.get("warning"):
                print(f"\nWarning: {result['warning']}")
            for i, evidence in enumerate(result["evidence"], 1):
                print(f"  [{i}] {evidence['source']} (score {evidence['score']:.3f})")
            return 0
        rag = RAGGraph()
        if args.command == "diagram":
            print(rag.graph.get_graph().draw_mermaid())
        elif args.command == "ask":
            if not args.question:
                p.error("'ask' needs a question")
            run_turn(rag, args.question, args.user, args.thread or str(uuid.uuid4()), args.verbose)
        else:
            thread = args.thread or str(uuid.uuid4())
            print(f"Ready (user={args.user}, thread={thread[:8]}). Type /exit to quit.")
            while True:
                try:
                    q = input("\nYou: ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if q == "/exit":
                    break
                if q:
                    try:
                        run_turn(rag, q, args.user, thread, args.verbose)
                    except Exception as exc:
                        print(f"Error: {exc}")
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
