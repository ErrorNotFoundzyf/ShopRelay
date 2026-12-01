"""Agent planning, intent, complexity and tool-result schemas."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.enums import IntentLabel, QueryComplexity, RetrievalStrategy, ToolRisk


class TurnMeaning(BaseModel):
    """Business label, optional grounded rewrite and read-only memory requirements."""

    label: IntentLabel
    normalized_query: str = Field(default="", max_length=4000)
    memory_needs: list[
        Literal[
            "in_use",
            "purchased",
            "wear_style",
            "noise_cancellation",
            "troubleshooting",
            "support",
            "products",
        ]
    ] = Field(default_factory=list)
    memory_query: str = Field(default="", max_length=500)
    constraint_quote: str = Field(default="", max_length=240)


class IntentResult(TurnMeaning):
    subrequests: list[str] = Field(default_factory=list, max_length=6)
    clause_meanings: dict[str, TurnMeaning] = Field(default_factory=dict, max_length=6)
    # 0~1 的置信度；规则给固定值，覆盖层纠偏时会抬到至少 0.93。
    confidence: float = Field(ge=0.0, le=1.0)
    # 判断依据，便于排障；覆盖层会追加 overlay:<label>。
    rationale: str = ""
    # 产生结果的提示词或规则版本，用于消融和回归对比。
    prompt_version: str


# complexity 与 strategy 没有跨字段一致性校验；图实际只消费 strategy。
class ComplexityResult(BaseModel):
    # 复杂度是解释性标签，用于展示、评测和观测。
    complexity: QueryComplexity
    # 处理策略决定下一节点；目前不与 complexity 做强绑定。
    strategy: RetrievalStrategy
    # 由模型或规则给出的 0~1 置信度，不参与当前条件边的分派。
    confidence: float = Field(ge=0.0, le=1.0)
    # 路由依据，便于排查模型与规则的分歧。
    rationale: str = ""


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    name: str
    success: bool
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    risk: ToolRisk = ToolRisk.READ
    truncated: bool = False


class PlanStep(BaseModel):
    step_id: int
    goal: str
    tool_name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    needs_retrieval: bool = False


class AgentPlan(BaseModel):
    steps: list[PlanStep]
    rationale: str = ""
