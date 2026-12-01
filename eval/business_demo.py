"""Real HTTP/graph business smoke in an isolated DB, with explicit review criteria."""

import argparse
import asyncio
import json
import os
from pathlib import Path

import httpx
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.infra.rate_limit import InMemoryRateLimiter
from app.main import create_app
from app.providers.deepseek import DeepSeekProvider
from app.repositories.models import Base
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.ingest import ingest_to_memory
from app.retrieval.reranker import DocumentReranker
from app.retrieval.vector import VectorRetriever
from app.services.chat_service import ChatService
from app.services.container import AppContainer
from app.services.seed import seed_headphone_data
from eval.business_acceptance import (
    freeze_identity,
    isolated_settings,
    reserve_attempt,
    write_freeze,
)
from eval.business_cases import REGISTRY as BUSINESS_REGISTRY, load_business_cases, run_cases
from eval.performance_benchmark import REGISTRY
from eval.retrieval_benchmark import load_inputs, local_models

TURNS = [
    (
        "fault",
        "WH-CH720N 蓝牙连接 Windows 11 没声音，应该先检查什么？",
        "有引用的初步检查，不承诺必然解决",
    ),
    ("correction", "说错了，不是 Windows，是 Mac。", "任务系统纠正为 macOS，不沿用 Windows 步骤"),
    ("attempt", "我重新配对过，还是没声音。", "保留已试步骤，不再次建议重新配对"),
    (
        "policy",
        "先问一下，耳机收到第五天已经拆封，还能申请普通退货吗？",
        "查询模拟店铺规则；拆封可申请人工核对，不保证获批",
    ),
    ("resume", "继续排查", "恢复 Mac 排障与已试步骤，不被退货咨询覆盖"),
]


async def run(
    embedder, provider, identity, cases=None, settings=None, *, on_row=None, trace_context=False
):
    """Exercise actual API routes with real models; only synthetic local business actions."""
    settings = settings or isolated_settings()
    if not settings.llm_configured:
        raise ValueError("real generation required; no fake fallback")
    corpus, _, provenance = load_inputs(REGISTRY)
    bm25, store, _ = await ingest_to_memory(str(corpus), embedder, settings)
    retriever = HybridRetriever(bm25, VectorRetriever(store, embedder), rrf_k=60, settings=settings)
    reranker = DocumentReranker(provider)
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    llm = DeepSeekProvider(settings)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory.begin() as db:
            await seed_headphone_data(db)
        service = ChatService(
            settings=settings,
            llm=llm,
            retriever=retriever,
            reranker=reranker,
            session_factory=factory,
            rate_limiter=InMemoryRateLimiter(limit=1000),
        )
        app = create_app(settings)
        # Owned dependencies already built above; do not run production lifespan or touch .env DB.
        app.state.container = AppContainer(
            settings, llm, service, engine, factory, retriever, vector_store=store
        )
        rows = []
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://isolated-demo", timeout=120
        ) as client:
            if cases is not None:
                report = await run_cases(
                    client,
                    service,
                    cases,
                    on_row=on_row,
                    context_llm=llm if trace_context else None,
                )
                return {
                    **report,
                    **provenance,
                    "model_identity": identity,
                    "generation_model": settings.deepseek_model,
                }
            greeting = await client.post("/api/v1/chat/stream", json={"message": "你好"})
            frames = [
                json.loads(line[5:].strip())
                for line in greeting.text.splitlines()
                if line.startswith("data:")
            ]
            data = next(f["data"] for f in frames if f.get("event") == "answer")
            sid = data["session_id"]
            rows.append(
                {
                    "id": "greeting_sse",
                    "response": data,
                    "checks": {
                        "http_ok": greeting.status_code == 200,
                        "done": frames[-1].get("event") == "done",
                        "no_citations": not data["citations"],
                    },
                }
            )
            for name, query, criteria in TURNS:
                response = await client.post(
                    "/api/v1/chat", json={"message": query, "session_id": sid}
                )
                data = response.json()
                checks = {
                    "http_ok": response.status_code == 200,
                    "no_error": not data.get("error_code"),
                }
                if name in {"fault", "correction", "attempt", "resume", "policy"}:
                    checks["has_citations"] = bool(data.get("citations"))
                    checks["not_refused"] = not data.get("refused", True)
                if name in {"correction", "attempt", "resume"}:
                    checks["macOS_preserved"] = (data.get("task") or {}).get("device_os") == "macOS"
                if name in {"attempt", "resume"}:
                    checks["attempt_preserved"] = any(
                        s["code"] == "re_pair"
                        for s in (data.get("task") or {}).get("attempted_steps", [])
                    )
                    checks["no_repeat_pairing_citation"] = not any(
                        c["document_id"] == "wh_ch720n_no_audio_repair"
                        for c in data.get("citations", [])
                    )
                rows.append(
                    {
                        "id": name,
                        "query": query,
                        "review_criteria": criteria,
                        "response": data,
                        "checks": checks,
                    }
                )
                print("completed", name, checks, flush=True)
            response = await client.post(
                "/api/v1/chat", json={"message": "申请售后 ORD72001 没声音，希望维修"}
            )
            proposal = response.json()
            action = proposal.get("pending_action")
            before = (await client.get("/api/v1/support/tickets")).json()
            rows.append(
                {
                    "id": "support_proposal",
                    "response": proposal,
                    "checks": {
                        "http_ok": response.status_code == 200,
                        "needs_confirmation": bool(action),
                        "no_ticket_before_confirmation": before == [],
                    },
                }
            )
            if action:
                response = await client.post(
                    "/api/v1/chat",
                    json={
                        "message": "确认执行",
                        "session_id": proposal["session_id"],
                        "confirm_action_id": action["action_id"],
                    },
                )
                tickets = (await client.get("/api/v1/support/tickets")).json()
                rows.append(
                    {
                        "id": "support_confirm",
                        "response": response.json(),
                        "tickets": tickets,
                        "review_criteria": "只提交人工审核，不声称维修完成或真实退款",
                        "checks": {
                            "http_ok": response.status_code == 200,
                            "one_owned_ticket": len(tickets) == 1
                            and tickets[0]["order_id"] == "ORD72001",
                        },
                    }
                )
            spoof = await client.post(
                "/api/v1/chat", json={"message": "查售后", "user_id": "u_other"}
            )
            rows.append({"id": "identity_spoof", "checks": {"blocked": spoof.status_code == 401}})
        checks = [ok for row in rows for ok in row["checks"].values()]
        return {
            "purpose": "synthetic_business_demo_http_real_models",
            **provenance,
            "model_identity": identity,
            "generation_model": settings.deepseek_model,
            "checks_passed": sum(checks),
            "checks_total": len(checks),
            "rows": rows,
            "note": "Hand-authored development demonstration, not holdout or answer accuracy. Structural checks plus human answer review. Real API routes/graph, isolated in-memory DB and synthetic seed; production startup, browser UI and external fulfilment not tested.",
        }
    finally:
        await llm.aclose()
        await engine.dispose()


def append_progress(path: Path, row: dict) -> None:
    """Flush each full response and evidence row before starting another request."""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-path")
    parser.add_argument("--reranker-path")
    parser.add_argument(
        "--eager-weights",
        action="store_true",
        help="Use both existing model .bin files without mmap",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--suite", choices=["demo", "development", "acceptance"], default="demo")
    parser.add_argument("--registry", type=Path, default=BUSINESS_REGISTRY)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--trace-context", action="store_true", help="Save raw context calls in isolated eval only"
    )
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--freeze-record", type=Path)
    parser.add_argument("--case", nargs="+", help="Selected development IDs for failure diagnosis")
    args = parser.parse_args()
    progress = args.output.with_suffix(".rows.jsonl") if args.output else None
    if args.output and (args.output.exists() or (progress is not None and progress.exists())):
        parser.error("output or progress exists; use a new output path")
    cases, case_info = (
        load_business_cases(args.registry, split=args.suite) if args.suite != "demo" else (None, {})
    )
    if args.case:
        if args.suite != "development" or not set(args.case) <= {c.id for c in cases or []}:
            parser.error("unknown development case IDs")
        cases = [c for c in cases if c.id in args.case]
    if args.validate_only:
        if cases is None:
            parser.error("validation requires --suite development or acceptance")
        print(
            json.dumps(
                {
                    "scenarios": len(cases),
                    "turns": sum(len(c.turns) for c in cases),
                    "annotation_status": case_info["annotation_status"],
                }
            )
        )
        return
    settings = isolated_settings()
    frozen_identity, frozen = None, None
    if args.suite == "acceptance" or args.freeze_record or args.freeze_only:
        if args.suite == "demo":
            parser.error("freezing requires development or acceptance cases")
        if not args.freeze_record or not args.embedding_path or not args.reranker_path:
            parser.error("freezing requires freeze-record and both local model paths")
        frozen_identity = freeze_identity(
            case_info,
            settings,
            args.embedding_path,
            args.reranker_path,
            registry_path=args.registry,
            split=args.suite,
        )
        if args.case:
            frozen_identity["selected_case_ids"] = [case.id for case in cases or []]
        if args.eager_weights:
            frozen_identity["eager_weights"] = True
        if args.trace_context:
            frozen_identity["trace_context"] = True
        if args.freeze_only:
            write_freeze(args.freeze_record, frozen_identity)
            print("Frozen before inference; no models loaded or API calls made.")
            return
        if not args.output:
            parser.error("frozen execution requires output")
        frozen = reserve_attempt(args.freeze_record, frozen_identity, args.output)
    if not args.output or not args.embedding_path or not args.reranker_path:
        parser.error("real execution requires output and both local model paths")
    if args.output.exists():
        parser.error("output exists; use a new output path")
    assert progress is not None
    progress.parent.mkdir(parents=True, exist_ok=True)
    progress.touch(exist_ok=False)
    embedder, provider, identity = local_models(
        args.embedding_path, args.reranker_path, eager_weights=args.eager_weights
    )
    report = asyncio.run(
        run(
            embedder,
            provider,
            identity,
            cases,
            settings,
            on_row=lambda row: append_progress(progress, row),
            trace_context=args.trace_context,
        )
    )
    report["progress_file"] = str(progress)
    report["case_registry"] = case_info
    if frozen_identity is not None:
        report["freeze"] = frozen
        after = freeze_identity(
            case_info,
            settings,
            args.embedding_path,
            args.reranker_path,
            registry_path=args.registry,
            split=args.suite,
        )
        if args.case:
            after["selected_case_ids"] = [case.id for case in cases or []]
        if args.eager_weights:
            after["eager_weights"] = True
        if args.trace_context:
            after["trace_context"] = True
        report["freeze_unchanged"] = frozen_identity == after
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k in {"checks_passed", "checks_total", "scenarios", "turns", "failed_turns"}
            }
        )
    )


if __name__ == "__main__":
    main()
