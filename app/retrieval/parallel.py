"""Bounded independent queries, with input-order merging and cancellation cleanup."""

import asyncio

from app.retrieval.scope import RetrievalScope
from app.schemas.retrieval import RetrievedChunk


async def retrieve_queries(
    retriever, queries: list[str], *, top_k: int, scope: RetrievalScope | None, concurrency: int
) -> list[list[RetrievedChunk]]:
    """Search independent rewrites without parallelizing dependent multi-hop steps.

    Args:
        retriever: Shared retriever with per-process branch admission limits.
        queries: Already deduplicated, budgeted queries in deterministic priority order.
        top_k: Per-query candidate budget.
        scope: Identical hard constraints for every query.
        concurrency: Maximum active queries within this bounded request batch.

    Returns:
        Candidate groups in query order, regardless of completion order.
    """
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def search(query):
        async with semaphore:
            return await retriever.retrieve(
                query, top_k=top_k, **({"scope": scope} if scope else {})
            )

    tasks = [asyncio.create_task(search(query)) for query in queries]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
