"""Tool registry construction."""

from app.retrieval.hybrid import HybridRetriever
from app.tools.aftersale_tools import (
    CancelOrderTool,
    CreateRefundRequestTool,
    CreateReturnRequestTool,
    GetRefundStatusTool,
)
from app.tools.base import Tool
from app.tools.knowledge_tools import (
    EscalateToHumanTool,
    GetCouponTool,
    GetWarrantyTool,
    SearchKnowledgeTool,
)
from app.tools.logistics_tools import TrackShipmentTool
from app.tools.order_tools import GetOrderItemsTool, GetOrderTool
from app.tools.product_tools import (
    CheckInventoryTool,
    GetProductDetailTool,
    RecommendProductsTool,
    SearchProductsTool,
)
from app.tools.registry import ToolRegistry
from app.tools.support_tools import (
    AddSupportInformationTool,
    CreateSupportTicketTool,
    GetSupportTicketsTool,
    ListHeadphoneOrdersTool,
    WithdrawSupportTicketTool,
)


def build_tool_registry(
    retriever: HybridRetriever, profile: str = "legacy", *, query_scope_enabled: bool = True
) -> ToolRegistry:
    """Process-scoped registry. DB-backed tools resolve the request session lazily."""
    registry = ToolRegistry()
    # Explicit annotation: the concrete classes mix RepositoryBackedTool with Tool,
    # so an unannotated list literal widens to `object` and fails type checking.
    # 这里一次性注册 15 个业务工具；各工具的风险等级在执行器读取的同一个实例上声明。
    tools: list[Tool] = [
        GetOrderTool(),
        GetOrderItemsTool(),
        TrackShipmentTool(),
        GetRefundStatusTool(),
        CreateRefundRequestTool(),
        CreateReturnRequestTool(),
        CancelOrderTool(),
        SearchProductsTool(),
        GetProductDetailTool(),
        RecommendProductsTool(),
        GetCouponTool(),
        CheckInventoryTool(),
        GetWarrantyTool(),
        SearchKnowledgeTool(retriever, profile=profile, query_scope_enabled=query_scope_enabled),
        EscalateToHumanTool(),
    ]
    for tool in tools:
        if profile == "headphones_v1" and tool.name in {
            "create_refund_request",
            "create_return_request",
            "escalate_to_human",
            "get_coupon",
            "get_warranty",
        }:
            continue
        registry.register(tool)
    if profile == "headphones_v1":
        for tool in [
            ListHeadphoneOrdersTool(),
            GetSupportTicketsTool(),
            CreateSupportTicketTool(),
            AddSupportInformationTool(),
            WithdrawSupportTicketTool(),
        ]:
            registry.register(tool)
    return registry
