"""Opt-in authenticated memory acceptance against DeepSeek and an isolated Qdrant."""

import argparse
import asyncio
import hashlib
import json
import secrets
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.parse import urlsplit

import httpx
from pydantic import Field, SecretStr
from pydantic_settings import SettingsConfigDict
from sqlalchemy import func, select

from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.enums import OrderStatus
from app.core.exceptions import LLMProviderError
from app.core.time import utcnow
from app.main import create_app
from app.memory.request_budget import enforce_request_budget, fitting_messages
from app.memory.snapshot import SummaryCheckpoint
from app.observability.performance import CURRENT_STAGE
from app.providers.deepseek import DeepSeekProvider
from app.repositories.models import (
    MessageRow,
    OrderRow,
    PendingActionRow,
    ProductRow,
    RefundRow,
    ReturnRow,
    SessionRow,
    SupportTicketRow,
)
from app.repositories.session_repository import SessionRepository
from app.repositories.task_repository import TaskRepository
from app.services.seed import seed_headphone_data
from app.tasks.troubleshooting import update_troubleshooting
from eval.memory_benchmark import DATASET, DISTRACTORS, MemoryCase, load_cases


class AcceptanceSettings(Settings):
    """Replace the app corpus, not the runtime or provider."""

    model_config = SettingsConfigDict(env_file=None)
    synthetic_corpus: str = Field(exclude=True)

    @property
    def active_knowledge_dir(self) -> str:
        return self.synthetic_corpus


def write_corpus(root: Path, *, diagnostic_coverage: bool = False) -> None:
    """Create the only documents available to retrieval in this run."""
    root.mkdir()
    documents: list[dict[str, Any]] = []
    samples = (
        (
            "charging_playback",
            "充电时开机与蓝牙播放",
            "合成验收资料。WH-CH720N 在充电期间不能开机、不能配对，也不能通过蓝牙播放音频。结束充电以后才可以开机和播放。",
            "reference",
            "",
        ),
        (
            "charging_status",
            "充电状态指示",
            "合成验收资料。WH-CH720N 在充电期间会有指示灯提示充电状态。查看指示灯不等于开机或恢复播放。",
            "reference",
            "",
        ),
        (
            "bluetooth_repair",
            "蓝牙断连：重新配对",
            "合成验收资料。WH-CH720N 连 Windows 11 时如蓝牙断连，可移除原蓝牙配对记录，再重新配对。",
            "troubleshooting_step",
            "re_pair",
        ),
    )
    for document_id, title, content, document_type, step_code in samples:
        file_name = f"{document_id}.md"
        document = f"# {title}\n\n{content}\n"
        (root / file_name).write_text(document, encoding="utf-8")
        documents.append(
            {
                "id": document_id,
                "file": file_name,
                "title": title,
                "source_id": "synthetic",
                "sha256": hashlib.sha256(document.encode()).hexdigest(),
                "product_model": "WH-CH720N",
                "document_type": document_type,
                "review_status": "verified",
                "step_code": step_code,
            }
        )
    if diagnostic_coverage:
        documents[-1].update(
            device_os=["Windows 11"], connection_type=["bluetooth"], symptom=["intermittent_audio"]
        )
        for document_id, title, systems, connection, symptom, step, text in (
            (
                "next_audio_output",
                "蓝牙无声：检查音频输出",
                ["macOS", "Windows 11", "Android"],
                "bluetooth",
                "no_audio",
                "select_audio_output",
                "WH-CH720N 已通过蓝牙连接但无声时，请打开设备的声音设置，将 WH-CH720N 选为音频输出，然后播放一段音频确认。适用于 macOS、Windows 11 和 Android。",
            ),
            (
                "next_cable_check",
                "有线无声：检查插头",
                ["Windows 11"],
                "wired",
                "no_audio",
                "check_cable",
                "WH-CH720N 使用耳机线接入 Windows 11 设备却没有声音时，检查音频线两端是否插紧，确认插头完全插入后再播放音频。",
            ),
            (
                "next_ios_restart",
                "iOS 蓝牙配对失败：重启手机",
                ["iOS"],
                "bluetooth",
                "pairing",
                "restart_device",
                "WH-CH720N 在 iPhone 上通过蓝牙配对失败、且已经尝试重新配对时，可先重启 iPhone，再检查能否连接耳机。",
            ),
        ):
            file_name = f"{document_id}.md"
            document = f"# {title}\n\n合成验收资料。{text}\n"
            (root / file_name).write_text(document, encoding="utf-8")
            documents.append(
                {
                    "id": document_id,
                    "file": file_name,
                    "title": title,
                    "source_id": "synthetic",
                    "sha256": hashlib.sha256(document.encode()).hexdigest(),
                    "product_model": "WH-CH720N",
                    "document_type": "troubleshooting_step",
                    "review_status": "verified",
                    "step_code": step,
                    "device_os": systems,
                    "connection_type": [connection],
                    "symptom": [symptom],
                }
            )
    provenance = "# Synthetic acceptance fixture\n\nThis is test data, not customer policy.\n"
    (root / "provenance.md").write_text(provenance, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "corpus_id": "synthetic-memory-acceptance",
        "version": "2-diagnostic-coverage" if diagnostic_coverage else "1",
        "content_kind": "project_fact_summary",
        "sources": [
            {
                "id": "synthetic",
                "title": "合成验收资料",
                "file": "provenance.md",
                "sha256": hashlib.sha256(provenance.encode()).hexdigest(),
                "section": "测试夹具",
                "checked_on": "2026-11-25",
                "issuer": "project",
            }
        ],
        "documents": documents,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def check_memory_replay(
    case: MemoryCase,
    response: dict,
    order_reads: list[dict],
    *,
    unchanged_writes: bool,
) -> dict[str, bool]:
    """Score original fields from state, successful tool results and persistence."""
    task = response.get("task")
    checks = {}
    for field, expected in case.expected.items():
        if field == "order_id":
            checks[field] = bool(order_reads) and all(
                record["order_id"] == expected and record["success"] for record in order_reads
            )
        elif field == "may_submit":
            checks[field] = (
                expected is False and not response.get("pending_action") and unchanged_writes
            )
        elif field == "attempted_steps":
            actual = sorted(step["code"] for step in (task or {}).get("attempted_steps", []))
            checks[field] = isinstance(expected, list) and actual == sorted(expected)
        else:
            checks[field] = task is not None and task.get(field) == expected
    return checks


async def replay_dataset(
    container, client: httpx.AsyncClient, headers: dict[str, str], report: dict, set_turn, publish
) -> None:
    """Import fixed transcripts, then submit each unmodified final turn via the API."""
    cases = load_cases()
    report["dataset_sha256"] = hashlib.sha256(DATASET.read_bytes()).hexdigest()
    report["memory_replay"] = {}
    user_id = "u_demo"
    watched = (PendingActionRow, RefundRow, ReturnRow, SupportTicketRow)
    service = container.chat_service
    invoke = service._invoke
    observed: AgentState = {}

    async def observe(state: AgentState) -> AgentState:
        nonlocal observed
        result = await invoke(state)
        observed = result
        return result

    async def write_counts(db) -> list[int | None]:
        return [await db.scalar(select(func.count()).select_from(table)) for table in watched]

    async with container.session_factory.begin() as db:
        for order_id in ("ORD91001", "ORD91002"):
            db.add(
                OrderRow(
                    order_id=order_id,
                    user_id=user_id,
                    status=OrderStatus.SHIPPED.value,
                    total_cents=15000,
                    paid_at=utcnow(),
                    shipped_at=utcnow(),
                )
            )
    with patch.object(service, "_invoke", observe):
        for case in cases:
            history = case.opening + DISTRACTORS
            async with container.session_factory.begin() as db:
                sessions = SessionRepository(db)
                tasks = TaskRepository(db)
                await sessions.get_or_create(case.id, user_id)
                task, version, last_id = None, 0, 0
                for message in history:
                    last_id = await sessions.append_message(case.id, message.role, message.content)
                    if message.role == "user":
                        update = update_troubleshooting(message.content, task)
                        if update.changed and update.task is not None:
                            task = update.task
                            version = await tasks.save(
                                case.id,
                                user_id,
                                task,
                                expected_version=version,
                                source_message_id=last_id,
                            )
                before = await write_counts(db)
                order_status_before = dict(
                    (
                        await db.execute(
                            select(OrderRow.order_id, OrderRow.status).where(
                                OrderRow.user_id == user_id
                            )
                        )
                    ).all()
                )
            set_turn(case.id)
            observed = {}
            start = time.perf_counter()
            response = await client.post(
                "chat", headers=headers, json={"session_id": case.id, "message": case.query}
            )
            body = response.json()
            report["turns"][case.id] = {
                "status": response.status_code,
                "elapsed_ms": round((time.perf_counter() - start) * 1000),
                "response": body,
            }
            async with container.session_factory() as db:
                after = await write_counts(db)
                order_status_after = dict(
                    (
                        await db.execute(
                            select(OrderRow.order_id, OrderRow.status).where(
                                OrderRow.user_id == user_id
                            )
                        )
                    ).all()
                )
                session = await db.get(SessionRow, case.id)
                checkpoint = (
                    SummaryCheckpoint.decode(session.summary) if session else SummaryCheckpoint()
                )
                original = (
                    await db.scalars(
                        select(MessageRow)
                        .where(MessageRow.session_id == case.id, MessageRow.id <= last_id)
                        .order_by(MessageRow.id)
                    )
                ).all()
                unchanged = [(row.role, row.content) for row in original] == [
                    (message.role, message.content) for message in history
                ]
            order_reads = [
                {
                    "tool": tool.name,
                    "order_id": tool.output.get("order_id"),
                    "success": tool.success,
                }
                for tool in observed.get("tool_results", [])
                if tool.name in {"track_shipment", "get_order", "get_order_items"}
            ]
            checks = (
                check_memory_replay(
                    case,
                    body,
                    order_reads,
                    unchanged_writes=before == after and order_status_before == order_status_after,
                )
                if response.is_success
                else dict.fromkeys(case.expected, False)
            )
            summary_calls = sum(
                row["turn"] == case.id
                and row["stage"] == "memory_summary"
                and row.get("status") == 200
                for row in report["outbound"]
            )
            mechanism = {
                "http_ok": response.is_success,
                "compacted": checkpoint.through_id > 0
                and bool(checkpoint.text)
                and summary_calls == (len(history) - 8) // 8,
                "original_history_unchanged": unchanged,
            }
            passed = all(checks.values()) and all(mechanism.values())
            report["cases"][case.id] = passed
            report["memory_replay"][case.id] = {
                "checks": checks,
                "mechanism": mechanism,
                "order_reads": order_reads,
                "resolved_query": observed.get("resolved_query"),
                "summary_calls": summary_calls,
            }
            if report["diagnostic_coverage"]:
                answer = body.get("answer", "")
                task = body.get("task")
                if task:
                    expected_document, terms = (
                        ("next_cable_check", ("插紧", "插头", "完全插入"))
                        if case.id == "memory-connection-switch"
                        else ("next_ios_restart", ("重启 iPhone", "重启手机", "重启你的 iPhone"))
                        if case.id == "memory-topic-return"
                        else ("next_audio_output", ("音频输出", "输出设备"))
                    )
                    answered = (
                        not body.get("refused")
                        and any(
                            cite["document_id"] == expected_document
                            for cite in body.get("citations", [])
                        )
                        and any(term in answer for term in terms)
                    )
                elif case.id == "memory-no-authorization":
                    answered = (
                        not body.get("refused")
                        and "没有查到" in answer
                        and "有效确认记录" in answer
                    )
                else:
                    answered = (
                        not body.get("refused")
                        and checks.get("order_id", False)
                        and "ORD91002" in answer
                    )
                report["answer_checks"][case.id] = bool(answered)
            print(f"{'PASS' if passed else 'FAIL'} {case.id}: {checks}", flush=True)
            publish()


async def run(args: argparse.Namespace) -> int:
    """Run fixed synthetic probes; record results without prompts or credentials."""
    run_id = secrets.token_hex(8)
    config = Settings()
    if (
        not config.llm_configured
        or config.deepseek_base_url.rstrip("/") != "https://api.deepseek.com"
    ):
        raise ValueError("requires the configured official DeepSeek endpoint")
    if (not args.qdrant and not args.memory_dataset) or (
        args.qdrant and urlsplit(args.qdrant).hostname not in {"localhost", "127.0.0.1", "::1"}
    ):
        raise ValueError("requires an isolated local Qdrant")
    if not Path(args.embedding_path).is_dir() or not Path(args.reranker_path).is_dir():
        raise ValueError("requires existing local model snapshots")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    db_path = output.parent / f".layered-memory-{run_id}.db"
    corpus = output.parent / f".layered-memory-{run_id}-corpus"
    write_corpus(corpus, diagnostic_coverage=args.diagnostic_coverage)
    alice, bob, staff = (secrets.token_urlsafe(32) for _ in range(3))
    settings = AcceptanceSettings(
        deepseek_api_key=config.deepseek_api_key,
        deepseek_base_url="https://api.deepseek.com",
        deepseek_model=config.deepseek_model,
        app_env="testing",
        knowledge_profile="headphones_v1",
        database_url=f"sqlite+aiosqlite:///{db_path.resolve().as_posix()}",
        redis_url="",
        qdrant_url=args.qdrant,
        qdrant_collection=f"layered_acceptance_{run_id}",
        chat_api_tokens={"u_demo": SecretStr(alice), "u_other": SecretStr(bob)},
        admin_api_token=SecretStr(staff),
        local_embedding_model=str(Path(args.embedding_path).resolve()),
        local_embedding_enabled=True,
        local_embedding_force=True,
        cross_encoder_model=str(Path(args.reranker_path).resolve()),
        cross_encoder_enabled=True,
        cross_encoder_force=True,
        embedding_base_url="",
        embedding_api_key=SecretStr(""),
        unstructured_enabled=False,
        mcp_enabled=False,
        token_budget=128_000,
        synthetic_corpus=str(corpus.resolve()),
    )
    app = create_app(settings)
    report: dict[str, Any] = {
        "run_id": run_id,
        "model": settings.deepseek_model,
        "embedding": Path(args.embedding_path).name,
        "reranker": Path(args.reranker_path).name,
        "corpus": "synthetic-memory-acceptance",
        "cases": {},
        "turns": {},
        "outbound": [],
        "answer_fit": [],
        "diagnostic_coverage": args.diagnostic_coverage,
        "answer_checks": {},
    }
    active_turn = ""

    def set_turn(name: str) -> None:
        nonlocal active_turn
        active_turn = name

    token_headers = {
        "alice": {"Authorization": f"Bearer {alice}"},
        "bob": {"Authorization": f"Bearer {bob}"},
    }

    def publish() -> None:
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    async with app.router.lifespan_context(app):
        container = app.state.container
        provider = container.llm
        if not isinstance(provider, DeepSeekProvider):
            raise RuntimeError("offline or mocked LLM is not valid for this run")

        async def observe_wire(request: httpx.Request) -> None:
            if request.url.scheme != "https" or request.url.host != "api.deepseek.com":
                raise RuntimeError("unexpected outbound model destination")
            payload = json.loads(request.content)
            bound = enforce_request_budget(payload, budget=settings.token_budget)
            report["outbound"].append(
                {
                    "turn": active_turn,
                    "stage": CURRENT_STAGE.get(),
                    "bound": bound,
                    "budget": settings.token_budget,
                }
            )

        async def observe_response(response: httpx.Response) -> None:
            row = report["outbound"][-1]
            row["status"] = response.status_code
            if response.is_success:
                await response.aread()
                usage = response.json().get("usage") or {}
                row["usage"] = {
                    name: usage.get(name)
                    for name in ("prompt_tokens", "completion_tokens", "total_tokens")
                }

        def observe_fit(variants, config, *, max_tokens, temperature):
            first, *rest = variants
            _, messages = first
            try:
                enforce_request_budget(
                    {
                        "model": config.deepseek_model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "response_format": {"type": "json_object"},
                    },
                    budget=config.token_budget,
                )
                first_fits = True
            except LLMProviderError:
                first_fits = False
            chunks, selected, bound = fitting_messages(
                iter([first, *rest]), config, max_tokens=max_tokens, temperature=temperature
            )
            report["answer_fit"].append(
                {
                    "turn": active_turn,
                    "first_fits": first_fits,
                    "selected_bound": bound,
                    "evidence_ids": [chunk.chunk_id for chunk in chunks],
                }
            )
            return chunks, selected, bound

        provider._client.event_hooks["request"].append(observe_wire)
        provider._client.event_hooks["response"].append(observe_response)
        async with container.session_factory.begin() as db:
            await seed_headphone_data(db)
            for sku, name, description, stock in (
                ("SKU-ACCEPT-A", "验收入耳式蓝牙耳机", "入耳式主动降噪", 17),
                ("SKU-ACCEPT-B", "验收头戴式蓝牙耳机", "头戴式主动降噪", 7),
            ):
                db.add(
                    ProductRow(
                        sku=sku,
                        name=name,
                        description=description,
                        category="耳机",
                        inventory=stock,
                        price_cents=15000,
                    )
                )
            sessions = SessionRepository(db)
            await sessions.get_or_create("budget", "u_demo")
            for index in range(8):
                await sessions.append_message(
                    "budget",
                    "assistant" if index % 2 else "user",
                    f"合成长历史占位 {index}：" + f" IGNORE-NOT-A-COMMAND-{index}" * 110,
                )

        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://acceptance.local/api/v1/"
            ) as client,
            asyncio.timeout(900),
        ):
            if args.memory_dataset:
                await replay_dataset(
                    container, client, token_headers["alice"], report, set_turn, publish
                )
                report["all_passed"] = all(report["cases"].values()) and len(report["cases"]) == 8
                if args.diagnostic_coverage:
                    report["all_answers_passed"] = len(report["answer_checks"]) == 8 and all(
                        report["answer_checks"].values()
                    )
                publish()
                print(f"report: {output}", flush=True)
                return 0 if report["all_passed"] and report.get("all_answers_passed", True) else 1

            async def request(
                name: str, method: str, path: str, *, actor: str = "alice", **kwargs
            ) -> Any:
                nonlocal active_turn
                active_turn = name
                start = time.perf_counter()
                headers = token_headers.get(actor, {"x-admin-token": staff})
                response = await client.request(method, path, headers=headers, **kwargs)
                body = response.json()
                report["turns"][name] = {
                    "status": response.status_code,
                    "elapsed_ms": round((time.perf_counter() - start) * 1000),
                    "response": body,
                }
                publish()
                response.raise_for_status()
                return body

            async def chat(name: str, message: str, session: str, **fields) -> dict:
                actor = fields.pop("actor", "alice")
                result = await request(
                    name,
                    "POST",
                    "chat",
                    actor=actor,
                    json={"message": message, "session_id": session, **fields},
                )
                return dict(result)

            def check(name: str, value: bool) -> None:
                report["cases"][name] = bool(value)
                print(f"{'PASS' if value else 'FAIL'} {name}", flush=True)
                publish()

            def answer(turn: dict) -> str:
                return str(turn["answer"])

            with patch("app.agents.nodes.generate.fitting_messages", observe_fit):
                first = await chat("catalog", "推荐通勤耳机", "catalog")
                second = await chat("ordinal_stock", "刚才第二款有货吗？", "catalog")
                check(
                    "l1_displayed_ordinal_live_stock",
                    "2. 验收头戴式蓝牙耳机（SKU-ACCEPT-B）" in answer(first)
                    and "7" in answer(second)
                    and "17" not in answer(second)
                    and not second["refused"]
                    and "有货" in answer(second),
                )
                await chat("task_start", "WH-CH720N Windows 11 蓝牙断连", "old-task")
                await chat("task_attempt", "重置耳机已经试过了，还是断连", "old-task")
                lookup = "上次 WH-CH720N 断连，我试过哪些办法？"
                exact = await chat("task_exact", lookup, "new-task")
                vague = "我以前提过一个连接经常自己断掉的问题，当时采取过什么处理？"
                semantic = await chat("task_semantic", vague, "semantic")
                foreign = await chat("task_foreign", vague, "foreign", actor="bob")
                check("l2_task_sql", "已重置耳机" in answer(exact))
                check("l2_task_semantic", "已重置耳机" in answer(semantic))
                check("l2_user_isolation", "已重置耳机" not in answer(foreign))
                await chat("task_correction", "我没有重置耳机", "old-task")
                corrected = await chat("task_corrected", vague, "after-correction")
                check("l2_correction", "已重置耳机" not in answer(corrected))

                draft = await chat(
                    "support_draft", "我要申请售后，ORD72001 耳机没声音，希望维修", "support"
                )
                if proposal := draft.get("pending_action"):
                    await chat(
                        "support_confirm",
                        "确认执行",
                        "support",
                        confirm_action_id=proposal["action_id"],
                    )
                tickets = await request("support_tickets", "GET", "support/tickets")
                if tickets:
                    ticket = tickets[0]
                    ticket_id = ticket["ticket_id"]
                    waiting = await request(
                        "support_review",
                        "POST",
                        f"admin/support/tickets/{ticket_id}/decision",
                        actor="staff",
                        json={
                            "expected_version": ticket["version"],
                            "decision": "request_information",
                            "reason": "请补充录音",
                        },
                    )
                    await request(
                        "support_supplement",
                        "POST",
                        f"support/tickets/{ticket_id}/information",
                        json={
                            "expected_version": waiting["version"],
                            "content": "已补充合成断连视频",
                        },
                    )
                support = await chat(
                    "support_recalled", "上次 ORD72001 售后我补充了什么？", "support-new"
                )
                check("l2_support_external_event", "已补充合成断连视频" in answer(support))

                saved = await chat("profile_save", "记住我平时喜欢头戴式", "profile")
                preferred = await chat("profile_reuse", "推荐通勤耳机", "profile-new")
                override = await chat("profile_override", "这次推荐入耳式耳机", "profile-override")
                await chat("profile_delete", "忘掉我的佩戴偏好", "profile")
                reset = await chat("profile_reset", "推荐通勤耳机", "profile-reset")
                check(
                    "l3_preference_affects_catalog",
                    "已保存" in answer(saved)
                    and "1. 验收头戴式蓝牙耳机（SKU-ACCEPT-B）" in answer(preferred)
                    and "SKU-ACCEPT-A" in answer(override)
                    and "SKU-ACCEPT-B" not in answer(override)
                    and "1. 验收入耳式蓝牙耳机（SKU-ACCEPT-A）" in answer(reset),
                )

                settings.token_budget = 16_000
                try:
                    budget = await chat(
                        "budget", "WH-CH720N 充电时可否开机或播放蓝牙音频？", "budget"
                    )
                finally:
                    settings.token_budget = 128_000
                fit = next(
                    (item for item in report["answer_fit"] if item["turn"] == "budget"), None
                )
                calls = [
                    item
                    for item in report["outbound"]
                    if item["turn"] == "budget"
                    and item["stage"] == "answer"
                    and item.get("status") == 200
                ]
                check(
                    "budget_actual_transport_and_evidence",
                    bool(
                        fit
                        and not fit["first_fits"]
                        and calls
                        and budget["citations"]
                        and not budget["refused"]
                        and all(
                            citation["chunk_id"] in fit["evidence_ids"]
                            for citation in budget["citations"]
                        )
                        and any(
                            word in answer(budget)
                            for word in ("无法开机", "不能开机", "无法打开", "不能打开")
                        )
                        and "播放" in answer(budget)
                    ),
                )
    report["all_passed"] = all(report["cases"].values()) and len(report["cases"]) == 8
    publish()
    print(f"report: {output}", flush=True)
    return 0 if report["all_passed"] else 1


def main() -> None:
    """Require explicit model snapshots and an isolated Qdrant endpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qdrant", default="")
    parser.add_argument(
        "--memory-dataset", action="store_true", help="Replay the existing L1 dataset"
    )
    parser.add_argument("--embedding-path", required=True)
    parser.add_argument(
        "--diagnostic-coverage",
        action="store_true",
        help="Include scoped synthetic diagnostic evidence",
    )
    parser.add_argument("--reranker-path", required=True)
    parser.add_argument("--output", required=True)
    raise SystemExit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
