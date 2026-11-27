"""Command-line interface for the RAG project."""
import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag import RAGPipeline  # noqa: E402


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Simple RAG with Claude")
    sub = parser.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", help="Build the vector index from documents")
    ing.add_argument("--data", default="data", help="Folder with .txt/.md/.pdf files")
    ing.add_argument("--index", default="index", help="Where to save the index")

    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    ask.add_argument("--index", default="index")
    ask.add_argument("-k", type=int, default=4, help="Number of chunks to retrieve")

    chat = sub.add_parser("chat", help="Interactive Q&A loop")
    chat.add_argument("--index", default="index")

    args = parser.parse_args()
    pipeline = RAGPipeline(index_dir=args.index)

    if args.command == "ingest":
        n = pipeline.ingest(args.data)
        print(f"Indexed {n} chunks from '{args.data}' into '{args.index}/'.")
    elif args.command == "ask":
        answer, ctx = pipeline.ask(args.question, args.k)
        print(f"\nAnswer:\n{answer}\n")
        print("Sources:", ", ".join(sorted({c['source'] for c in ctx})))
    else:
        print("Type 'exit' to quit.")
        while True:
            q = input("\nYou: ").strip()
            if q.lower() in {"exit", "quit", ""}:
                break
            answer, _ = pipeline.ask(q)
            print(f"\nClaude: {answer}")


if __name__ == "__main__":
    main()
