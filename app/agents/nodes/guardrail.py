"""Input guardrail node for injection and scope checks."""

from app.agents.state import AgentState
from app.core.enums import RetrievalStrategy
from app.core.exceptions import GuardrailError
from app.guardrails.boundary import account_action_refusal, assert_in_scope
from app.guardrails.injection import detect_prompt_injection


async def guardrail_node(state: AgentState) -> dict:
    # Reject explicit unsafe topics before deterministic task shortcuts as well.
    try:
        detect_prompt_injection(state["user_query"])
        assert_in_scope(state["user_query"])
    except GuardrailError as exc:
        return {
            # 命中护栏不是服务故障：记录拒答状态，让图走 refuse_answer，最终仍返回 HTTP 200。
            "refused": True,
            "strategy": RetrievalStrategy.REFUSE,
            "final_answer": "请求被安全策略拦截。",
            "error": exc.error_code.value,
        }
    if refusal := account_action_refusal(state["user_query"]):
        return {
            "refused": True,
            "strategy": RetrievalStrategy.REFUSE,
            "final_answer": refusal,
        }
    # 通过检查时返回空字典，表示不更新任何状态字段。
    return {}
