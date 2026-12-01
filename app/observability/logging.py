"""Structured JSON logging setup."""

from __future__ import annotations

import logging
from contextvars import ContextVar

try:
    from pythonjsonlogger.jsonlogger import JsonFormatter
except ImportError:  # python-json-logger >= 3
    from pythonjsonlogger.json import JsonFormatter

from app.config.settings import Settings
from app.core.security import mask_pii

trace_id_var: ContextVar[str] = ContextVar("trace_id", default="-")
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

# 默认值 "-" 让未绑定请求上下文的启动日志也能输出固定字段；请求进入后由中间件覆盖。


class ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # 每条日志都注入当前请求 ID；ContextVar 在异步任务间隔离，不会互相串号。
        record.trace_id = trace_id_var.get()
        record.request_id = request_id_var.get()
        if isinstance(getattr(record, "msg", None), str):
            # 只对 record.msg 做脱敏；格式化参数、extra 字段和异常文本不在这里处理，
            # 因此密钥、订单号等敏感值本来就不应写入日志。
            record.msg = mask_pii(record.msg)
        return True


def configure_logging(settings: Settings) -> None:
    handler = logging.StreamHandler()
    # JsonFormatter 一行输出一个 JSON 对象，字段名与文档约定（时间、级别、trace_id 等）一致。
    formatter = JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s %(trace_id)s %(request_id)s"
    )
    handler.setFormatter(formatter)
    handler.addFilter(ContextFilter())
    root = logging.getLogger()
    # 清空 root handler，避免 uvicorn 或测试重复安装处理器导致同一条日志输出多次。
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(settings.log_level.upper())
