"""
CLI entry point for QAAgent.

Usage (after pip install):
  qaagent --query "What is RAG?"
  qaagent --query "Compare self-rag vs raptor" --debug
  qaagent --query "Follow-up" --thread-id my-session

Usage (development):
  python -m qaagent --query "What is RAG?"
"""
import argparse
import asyncio
import uuid
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from . import config
from .graph import build_graph
from .logging_config import setup_logging, get_logger
from .state import AgentState

setup_logging()
log = get_logger("main")


def _get_checkpoint_db() -> str:
    config.MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    return str(config.MEMORY_DIR / "checkpoints.db")


def _initial_state(query: str, chat_history: list[str], args: argparse.Namespace) -> AgentState:
    return AgentState(
        query             = query,
        resolved_query    = "",
        chat_history      = chat_history,
        sufficiency_threshold = args.sufficiency_threshold,
        min_coverage          = args.min_coverage,
        human_threshold       = args.human_threshold,
        top_k                 = args.top_k,
        strategy          = "",
        search_queries    = [],
        out_of_scope_note = "",
        retrieved_chunks  = [],
        hop_count         = 0,
        reasoner_decision = "",
        top_score         = 0.0,
        coverage          = 0.0,
        final_answer      = "",
        sources_used      = [],
        llm_calls         = 0,
    )


def _print_debug(state: dict) -> None:
    print("\n" + "=" * 60)
    resolved = state.get("resolved_query", "")
    if resolved and resolved != state.get("query", ""):
        print(f"  resolved_query  : {resolved}")
    print(f"  strategy        : {state.get('strategy')}")
    print(f"  search_queries  : {state.get('search_queries')}")
    print(f"  hop_count       : {state.get('hop_count')}")
    print(f"  chunks returned : {len(state.get('retrieved_chunks', []))}")
    print(f"  reasoner        : {state.get('reasoner_decision')}  "
          f"(top_score={state.get('top_score', 0.0):.3f}  "
          f"coverage={state.get('coverage', 0.0):.1%})")
    print(f"  llm_calls       : {state.get('llm_calls')}")
    print("=" * 60)


def _print_summary(state: dict) -> None:
    print("\n── RUN SUMMARY ─────────────────────────────────────────────")
    print(f"  strategy   : {state.get('strategy', '?')}")
    print(f"  hops       : {state.get('hop_count', 0)}")
    print(f"  llm_calls  : {state.get('llm_calls', 0)}")
    print(f"  top_score  : {state.get('top_score', 0.0):.3f}")
    print(f"  coverage   : {state.get('coverage', 0.0):.1%}")
    sources = state.get("sources_used", [])
    if sources:
        print(f"  sources    :")
        for s in sources:
            print(f"    • {s}")
    history = state.get("chat_history", [])
    print(f"  history    : {len(history)} turn(s) stored")
    print("────────────────────────────────────────────────────────────")


def _handle_interrupt(payload: dict) -> str:
    print("\n" + "!" * 60)
    print("  HUMAN REVIEW NEEDED")
    print(f"  Reason     : {payload.get('reason', '')}")
    print(f"  Query      : {payload.get('current_query', '')}")
    print(f"  Top score  : {payload.get('top_score', '?')}  "
          f"(hard floor = {payload.get('hard_floor', '?')})")
    print(f"\n{payload.get('instruction', '')}")
    print("!" * 60)
    return input("  Your input: ").strip()


async def run(query: str, debug: bool, thread_id: str, args: argparse.Namespace) -> None:
    log.info("Starting — query=%r  thread=%s", query, thread_id)
    cfg = {"configurable": {"thread_id": thread_id}}

    async with AsyncSqliteSaver.from_conn_string(_get_checkpoint_db()) as checkpointer:
        g = build_graph(checkpointer)

        prev_state   = await g.aget_state(cfg)
        chat_history = (prev_state.values or {}).get("chat_history", [])
        if chat_history:
            log.info("Loaded %d prior turn(s) from thread %s", len(chat_history), thread_id)

        initial = _initial_state(query, chat_history, args)

        if debug:
            accumulated = dict(initial)
            async for step in g.astream(initial, cfg, stream_mode="updates"):
                if not isinstance(step, dict):
                    continue
                for node_name, delta in step.items():
                    if node_name.startswith("__"):
                        continue
                    if isinstance(delta, dict):
                        accumulated.update(delta)
                    print(f"[node: {node_name}]")
                    _print_debug(accumulated)
            final_state = accumulated
        else:
            final_state = await g.ainvoke(initial, cfg)

        while True:
            graph_state = await g.aget_state(cfg)
            interrupts  = [i for t in graph_state.tasks
                           for i in getattr(t, "interrupts", [])]
            if not interrupts:
                break

            user_input = _handle_interrupt(interrupts[0].value)

            if debug:
                accumulated = dict(final_state)
                async for step in g.astream(Command(resume=user_input), cfg,
                                            stream_mode="updates"):
                    if not isinstance(step, dict):
                        continue
                    for node_name, delta in step.items():
                        if node_name.startswith("__"):
                            continue
                        if isinstance(delta, dict):
                            accumulated.update(delta)
                        print(f"[node: {node_name}]")
                        _print_debug(accumulated)
                final_state = accumulated
            else:
                final_state = await g.ainvoke(Command(resume=user_input), cfg)

        print(f"\nQuery: {query}\n")
        print("── ANSWER ──────────────────────────────────────────────────")
        print(final_state.get("final_answer", "No answer generated."))
        _print_summary(final_state)


def main():
    parser = argparse.ArgumentParser(description="QAAgent — answers from your knowledge base")
    parser.add_argument("--query",     required=True,  help="Question to answer")
    parser.add_argument("--debug",     action="store_true", help="Print state after each node")
    parser.add_argument("--thread-id", default=None,   help="Session ID for conversation memory")
    parser.add_argument("--sufficiency-threshold", type=float,
                        default=config.SUFFICIENCY_THRESHOLD)
    parser.add_argument("--min-coverage", type=float,
                        default=config.MIN_COVERAGE)
    parser.add_argument("--human-threshold", type=float,
                        default=config.HUMAN_THRESHOLD)
    parser.add_argument("--top-k", type=int,
                        default=config.TOP_K)
    args = parser.parse_args()

    thread_id = args.thread_id or str(uuid.uuid4())[:8]
    asyncio.run(run(args.query, args.debug, thread_id, args))


if __name__ == "__main__":
    main()
