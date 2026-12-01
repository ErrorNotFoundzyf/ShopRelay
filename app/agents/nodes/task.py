"""Apply deterministic troubleshooting updates after the input safety gate."""

from app.agents.state import AgentState
from app.tasks.support_intake import needs_support_workflow
from app.tasks.troubleshooting import TaskUpdate, update_troubleshooting


async def update_task_node(state: AgentState) -> dict:
    """Only user reports update the optional task; confirmed writes bypass this node."""
    if state.get("confirmed_action"):
        return {"task_changed": False, "task_context_applies": False, "task_reply": ""}
    if (
        state.get("memory_reply")
        or needs_support_workflow(state)
        or ((analysis := state.get("intent")) and analysis.subrequests)
    ):
        return {"task_context_applies": False, "task_reply": ""}
    intent = state.get("intent")
    update = update_troubleshooting(
        state["user_query"],
        state.get("task"),
        profile_model=state.get("profile_model"),
        constraint_quote=intent.constraint_quote if intent else "",
    )
    if update.applies and update.task and state.get("resolved_product_query"):
        current = update.task
        if current.awaiting_field == "product_model" and not current.product_model:
            models = {
                event.object_id
                for event in state.get("memory_episodes", [])
                if event.kind == "troubleshooting"
            }
            if len(models) == 1:
                model = next(iter(models))
                update = TaskUpdate(
                    task=current,
                    changed=False,
                    applies=True,
                    reply=f"你是要继续排查之前的 {model} 吗？请确认型号和当前连接方式。",
                )
    return {
        "task": update.task,
        "task_changed": update.changed,
        "task_context_applies": update.applies,
        "task_reply": update.reply,
    }
