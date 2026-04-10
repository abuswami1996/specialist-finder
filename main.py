"""Specialist Finder -- an agent that finds medical specialists via ZocDoc + web research.

Usage:
    python main.py --condition "endometriosis" --city "New York" --state "New York" --insurance "Cigna"
    python main.py  # interactive mode
"""

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def run(condition: str, city: str, state: str, insurance: str, min_results: int = 3):
    """Create the agent and stream its execution."""
    from agent import create_specialist_agent
    from tools import configure

    output_path = Path(f"specialists_{condition.replace(' ', '_').lower()}.csv")
    configure(output_path=output_path, min_results=min_results)

    agent, messages = create_specialist_agent(
        condition, city, state, insurance, min_results=min_results,
    )

    logger.info("Agent started. Searching for %s specialists in %s, %s (%s)...",
                condition, city, state, insurance)

    for chunk in agent.stream(messages, stream_mode="updates"):
        _print_update(chunk)

    logger.info("Done. Results written to %s", output_path)


def _print_update(chunk):
    """Print a human-readable summary of each agent step."""
    messages = _extract_messages(chunk)
    for msg in messages:
        _print_message(msg)


def _extract_messages(chunk) -> list:
    """Pull message objects out of whatever shape the stream chunk is."""
    if isinstance(chunk, list):
        return chunk
    if isinstance(chunk, dict):
        msgs = []
        for value in chunk.values():
            msgs.extend(_extract_messages(value))
        return msgs
    if hasattr(chunk, "tool_calls") or hasattr(chunk, "content"):
        return [chunk]
    return []


def _print_message(msg):
    """Format and print a single message from the agent stream."""
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        for tc in msg.tool_calls:
            args_summary = ", ".join(
                f"{k}={repr(v)[:80]}" for k, v in tc["args"].items()
            )
            print(f"\n>> TOOL CALL: {tc['name']}({args_summary})")
        if hasattr(msg, "content") and msg.content:
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            if text.strip():
                print(f"   (thinking: {text[:200]})")
    elif hasattr(msg, "content") and msg.content:
        role = getattr(msg, "type", "unknown")
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        if role == "tool":
            preview = content[:300] + ("..." if len(content) > 300 else "")
            print(f"   <- {preview}")
        elif role == "ai":
            print(f"\n## Agent: {content}")


def main():
    parser = argparse.ArgumentParser(
        description="Find medical specialists via an AI agent that searches ZocDoc and the web"
    )
    parser.add_argument("--condition", help="Medical condition (e.g. 'endometriosis')")
    parser.add_argument("--city", help="City (e.g. 'New York')")
    parser.add_argument("--state", help="State (e.g. 'New York')")
    parser.add_argument("--insurance", help="Insurance carrier (e.g. 'Cigna')")
    parser.add_argument("--min-results", type=int, default=3,
                        help="Minimum number of specialists to find (default: 3)")
    args = parser.parse_args()

    condition = args.condition or input("Condition (e.g. endometriosis): ").strip()
    city = args.city or input("City (e.g. New York): ").strip()
    state = args.state or input("State (e.g. New York): ").strip()
    insurance = args.insurance or input("Insurance carrier (e.g. Cigna): ").strip()

    if not all([condition, city, state, insurance]):
        print("All fields are required.", file=sys.stderr)
        sys.exit(1)

    run(condition, city, state, insurance, min_results=args.min_results)


if __name__ == "__main__":
    main()
