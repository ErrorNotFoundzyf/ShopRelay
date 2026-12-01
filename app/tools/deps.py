"""Repository-backed tool base."""

from app.core.request_scope import get_db_session
from app.repositories.order_repository import OrderRepository


class RepositoryBackedTool:
    """Tools hold an optional repo for tests; production resolves the request session."""

    def __init__(self, repository: OrderRepository | None = None) -> None:
        self._repository = repository

    @property
    def repository(self) -> OrderRepository:
        if self._repository is not None:
            # 测试可以注入固定仓库；生产环境不持有全局会话。
            return self._repository
        # 每次调用都从请求上下文解析同一个 AsyncSession，写操作共享同一事务。
        return OrderRepository(get_db_session())
