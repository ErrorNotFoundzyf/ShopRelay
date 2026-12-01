"""Render conversation history as untrusted data and select the resolved question."""

import json
from collections.abc import Iterator

from app.agents.state import AgentState


def conversation_context(state: AgentState) -> str:
    """Keep historical roles inside JSON data, never elevate them to system messages."""
    task = state.get("task")
    context: dict[str, object] = {
        "summary": state.get("summary") or "",
        "history_incomplete": state.get("memory_backlog", False),
        "recent_messages": [m.model_dump() for m in state.get("messages") or []],
        "task": task.model_dump(mode="json")
        if task is not None and state.get("task_context_applies")
        else None,
    }
    if task and state.get("task_context_applies") and task.constraints:
        context["task"] = {
            **task.model_dump(mode="json"),
            "constraints": [item.model_dump() for item in task.applicable_constraints()],
        }
    if preferences := state.get("profile_preferences"):
        context["user_preferences"] = preferences
    if episodes := state.get("memory_episodes"):
        attempted = (
            {step.code for step in task.attempted_steps}
            if task and state.get("task_context_applies")
            else set()
        )
        historical_events = [
            {
                "source": event.episode_id,
                "date": event.occurred_at.date().isoformat(),
                "text": event.text,
            }
            for event in episodes
            if not (
                task
                and event.object_id == task.product_model
                and event.step_code in attempted
                and event.group_id == task.task_id
            )
        ]
        if historical_events:
            context["historical_events"] = historical_events
    return json.dumps(context, ensure_ascii=False)


def context_variants(state: AgentState, *, retain_history: bool = False) -> Iterator[str]:
    """Render all covered history, leaving compression to the rolling loader."""
    yield conversation_context(state)


def contextual_query(state: AgentState) -> str:
    """Return a standalone question without modifying the user's original text."""
    return state.get("resolved_query") or state["user_query"]
