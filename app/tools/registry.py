"""Tool registry and dispatch."""

from __future__ import annotations

from app.core.exceptions import InvalidRequestError
from app.tools.base import Tool


class ToolRegistry:
    def __init__(self) -> None:
        # 进程级注册表：工具实例在服务启动时创建一次，请求之间按名称复用。
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            # 模型可能输出不存在的工具名；这里统一转成可解释的参数错误。
            raise InvalidRequestError(f"unknown tool: {name}") from exc

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def openai_tools(self) -> list[dict]:
        # 暴露给模型的工具目录与执行时查找来源相同，但执行器仍会做权限校验。
        return [tool.openai_schema() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)
