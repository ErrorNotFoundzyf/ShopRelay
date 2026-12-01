"""Idempotency-key storage for write operations."""

import json

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.error_codes import ErrorCode
from app.core.exceptions import AppError
from app.repositories.models import IdempotencyRow


class IdempotencyRepository:
    """按幂等键保存首次写操作的响应，并用参数指纹区分重试与参数冲突。"""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_if_matches(self, key: str, fingerprint: str) -> dict | None:
        row = await self._session.get(IdempotencyRow, key)
        if row is None:
            # 分支一：首次使用该键，调用方应执行工具并随后 put。
            return None
        if row.fingerprint != fingerprint:
            # 分支二：同键不同参数，拒绝复用旧结果并返回 409 冲突。
            raise AppError(
                "idempotency key reused with different payload",
                error_code=ErrorCode.IDEMPOTENCY_CONFLICT,
                http_status=409,
            )
        # 分支三：同键同指纹，说明是重复提交，直接复用首次响应。
        return json.loads(row.response_json)

    async def put(self, key: str, fingerprint: str, response: dict) -> None:
        existing = await self._session.get(IdempotencyRow, key)
        if existing is not None:
            if existing.fingerprint != fingerprint:
                # 已存在同键但参数不同：拒绝覆盖首次结果。
                raise AppError(
                    "idempotency key reused with different payload",
                    error_code=ErrorCode.IDEMPOTENCY_CONFLICT,
                    http_status=409,
                )
            # 已存在且指纹一致：重复写入是幂等的，不更新首次响应。
            return
        # 仅加入当前事务；commit 由 ChatService 负责，失败时整笔业务写入一起回滚。
        self._session.add(
            IdempotencyRow(
                key=key,
                fingerprint=fingerprint,
                response_json=json.dumps(response, ensure_ascii=False),
            )
        )
        # 注意这是“先查后插”；并发首写仍可能撞主键，数据库主键是最后一道约束。
