"""Liveness and readiness probes."""

from fastapi import APIRouter, Depends

from app.api.dependencies import get_container
from app.schemas.health import DependencyStatus, LivenessResponse, ReadinessResponse
from app.services.container import AppContainer

router = APIRouter(tags=["health"])


@router.get("/health", response_model=LivenessResponse)
async def liveness() -> LivenessResponse:
    # liveness 只证明进程还能响应，不检查数据库或外部依赖；容器重启判断用它。
    return LivenessResponse()


@router.get("/ready", response_model=ReadinessResponse)
async def readiness(
    container: AppContainer = Depends(get_container),
) -> ReadinessResponse:
    # readiness 检查硬依赖 database；Redis、Qdrant 和 LLM 只报告状态，不阻止整体 ready。
    """Hard dependency: database. Redis / Qdrant / LLM key are reported but optional."""
    deps: list[DependencyStatus] = []
    try:
        from sqlalchemy import text

        async with container.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        deps.append(DependencyStatus(name="database", ready=True))
    except Exception as exc:
        deps.append(DependencyStatus(name="database", ready=False, detail=type(exc).__name__))

    llm_ok = await container.llm.ping()
    deps.append(
        DependencyStatus(
            name="llm",
            ready=llm_ok,
            detail="configured" if llm_ok else "missing_api_key_using_fake",
        )
    )
    if container.redis is not None:
        try:
            await container.redis.ping()
            deps.append(DependencyStatus(name="redis", ready=True))
        except Exception as exc:
            deps.append(DependencyStatus(name="redis", ready=False, detail=type(exc).__name__))
    else:
        deps.append(DependencyStatus(name="redis", ready=True, detail="not_configured"))

    store = container.vector_store
    if store is not None:
        try:
            # QdrantVectorStore.ping 是同步调用；在当前 async 路由里直接执行可能阻塞事件循环。
            vector_ok = bool(store.ping())
            deps.append(
                DependencyStatus(
                    name="vector_store",
                    ready=vector_ok,
                    detail=type(store).__name__,
                )
            )
        except Exception as exc:
            deps.append(
                DependencyStatus(name="vector_store", ready=False, detail=type(exc).__name__)
            )

    # 只有 database 参与最终 ready 判断；Redis/Qdrant/LLM 的失败只出现在 dependencies 明细中。
    # 注意：该路由即使 ready=False 仍默认返回 HTTP 200，探针必须解析 JSON，不能只看状态码。
    ready = all(item.ready for item in deps if item.name == "database")
    return ReadinessResponse(ready=ready, dependencies=deps)
