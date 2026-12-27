"""Step 3, tier 2: a bounded tool loop for questions that chain several facts.

The AI picks read-only tools (agent_tools), at most MAX_ROUNDS rounds and MAX_TOOLS tool runs,
then answers from what the tools returned only. Past the cap it is asked to answer with what
it has. Old tool results are trimmed first when the prompt nears num_ctx; the instructions
never are.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field

from jarvis.agent_tools import TOOL_SPECS, ToolResult
from jarvis.llm import CHARS_PER_TOKEN, NUM_CTX, REPLY_RESERVE, ToolsUnsupported
from jarvis.logs import get_logger

log = get_logger(__name__)

MAX_ROUNDS = 3
MAX_TOOLS = 4
TRIMMED = "(trimmed)"

AGENT_PROMPT = """You are Eleven Companion, a voice assistant for HorizonXI, a Final Fantasy XI server locked to the level-75 era, talking to a player in game.
Use the tools to find the facts the question needs, then answer.
Rules:
1. Every fact (level, place, cell, price, rate, cap, name) comes from a tool result. Never use outside knowledge. If the tools do not give it, say you do not know it.
2. Say the warnings the tools return (level too low, skill cap, danger, rare, budget).
3. Fit the answer to the player: their job, level and skills from the character tool.
4. Reply in 1 to 4 short spoken sentences, plain text, no lists, no markdown, no URLs.
5. Keep game names exactly as the tools write them.
6. Reply in English."""
ANSWER_NOW = "Answer now with what you have."
BUDGET_CHARS = int((NUM_CTX - REPLY_RESERVE) * CHARS_PER_TOKEN) - len(AGENT_PROMPT) - len(json.dumps(TOOL_SPECS))


@dataclass
class AgentResult:
    text: str
    used: list = field(default_factory=list)  # (tool, args, ToolResult)
    capped: bool = False


def _args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        out = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return out if isinstance(out, dict) else {}


def _trim(msgs: list[dict], budget: int) -> None:
    """Oldest tool results become TRIMMED until the conversation fits `budget` characters."""
    size = sum(len(m.get("content") or "") for m in msgs[1:])
    for m in msgs:
        if size <= budget:
            return
        if m.get("role") == "tool" and m["content"] != TRIMMED:
            size -= len(m["content"]) - len(TRIMMED)
            m["content"] = TRIMMED


def run_agent(llm, question: str, lang: str, player_line: str | None, box, cancel: threading.Event,
              max_rounds: int = MAX_ROUNDS, max_tools: int = MAX_TOOLS, budget_chars: int = BUDGET_CHARS,
              timeout_s=lambda: 15.0, raise_unsupported: bool = False) -> AgentResult | None:
    """None: cancelled, empty answer or any failure (the caller takes the wiki path).
    ToolsUnsupported is raised only with raise_unsupported (the caller then stops trying)."""
    user = ([f"Player: {player_line}"] if player_line else []) + [
        "Reply language: English", f"Question: {question.strip()}"]
    msgs = [{"role": "system", "content": AGENT_PROMPT}, {"role": "user", "content": "\n".join(user)}]
    used: list = []
    capped = False
    for rnd in range(max_rounds + 1):
        if cancel.is_set():
            return None
        open_ = rnd < max_rounds and len(used) < max_tools
        if not open_ and not capped:
            capped = True
            msgs.append({"role": "user", "content": ANSWER_NOW})
        _trim(msgs, budget_chars)
        t1 = time.perf_counter()
        try:
            msg = llm.chat_tools(msgs, TOOL_SPECS if open_ else [], timeout_s=max(1.0, timeout_s()))
            log.info("agent round %d: %d ms", rnd, (time.perf_counter() - t1) * 1000)
        except ToolsUnsupported:
            if raise_unsupported:
                raise
            return None
        except Exception as e:  # noqa: BLE001
            log.info("agent call failed: %s", e)
            return None
        calls = msg.get("tool_calls") or []
        if calls and open_:
            msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for c in calls:
                if len(used) >= max_tools:
                    break
                fn = c.get("function") or {}
                name, args = str(fn.get("name") or ""), _args(fn.get("arguments"))
                r = box.run(name, args) if not cancel.is_set() else ToolResult("cancelled")
                log.info("agent tool %s %s -> %d chars", name, args, len(r.text))
                used.append((name, args, r))
                msgs.append({"role": "tool", "content": r.text, "tool_name": name})
            continue
        text = (msg.get("content") or "").strip()
        return AgentResult(text, used, capped) if text and used else None
    return None
