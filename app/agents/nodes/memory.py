"""Record the current turn; persisted history is compacted before the next request."""

from pydantic import ValidationError

from app.agents.state import AgentState
from app.schemas.chat import ChatMessage
from app.schemas.memory import PresentedProduct


async def memory_node(state: AgentState) -> dict:
    # 先复制 state 中的列表，避免原地修改其他节点仍可能引用的对象。
    messages = list(state.get("messages") or [])
    # 本轮用户问题和最终答案也计入历史；拒绝回答时只有用户消息会被追加。
    messages.append(ChatMessage(role="user", content=state["user_query"]))
    final_answer = state.get("final_answer")
    displayed: list[PresentedProduct] = []
    if (
        final_answer
        and not state.get("refused")
        and not state.get("clarification_question")
        and not state.get("pending_action")
    ):
        results = state.get("tool_results") or []
        for result in sorted(results, key=lambda result: result.name != "recommend_products"):
            if not result.success or result.name not in {"recommend_products", "search_products"}:
                continue
            items = result.output.get("products")
            if not isinstance(items, list):
                continue
            for item in items:
                try:
                    product = PresentedProduct.model_validate(item)
                except ValidationError:
                    continue
                if product.sku not in {entry.sku for entry in displayed}:
                    displayed.append(product)
            if displayed:
                break
    if displayed and final_answer:
        listing = "\n".join(
            f"{rank}. {product.name}（{product.sku}）"
            for rank, product in enumerate(displayed, start=1)
        )
        plan = state.get("plan")
        if plan and plan.rationale == "catalog_recommendation":
            final_answer = f"本轮推荐商品（按顺序）：\n\n{listing}"
        else:
            final_answer = f"{final_answer}\n\n本轮展示商品（按顺序）：\n\n{listing}"
    if final_answer:
        messages.append(ChatMessage(role="assistant", content=final_answer))
    # Compaction happens at request preparation, before any raw messages are
    # discarded. New messages receive DB IDs on persistence and are summarized
    # on a later request; this node must not overwrite the persisted watermark.
    update: dict = {"messages": messages}
    if displayed:
        update.update(final_answer=final_answer, displayed_products=displayed)
    return update
