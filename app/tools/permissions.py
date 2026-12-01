"""Tool permission checks by risk level."""

from app.core.enums import ToolRisk
from app.core.exceptions import ToolPermissionError
from app.tools.base import Tool

WRITE_RISKS = {ToolRisk.WRITE, ToolRisk.DESTRUCTIVE}
# 注意 EXTERNAL 不在集合中：例如转人工当前不走 confirm_action_id 确认流程。


def assert_permitted(tool: Tool, *, confirmed: bool) -> None:
    # confirmed 必须由服务端从有效确认凭证推导，不能相信模型自称“用户已同意”。
    if tool.risk in WRITE_RISKS and not confirmed:
        raise ToolPermissionError(
            f"{tool.name} is {tool.risk.value} and requires explicit user confirmation"
        )
