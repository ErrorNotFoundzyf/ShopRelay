"""Customer/staff identity separation and actual HTTP review transitions."""

import re
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.main import create_app
from app.services.seed import seed_headphone_data

ALICE = "alice-customer-test-token-000000000000"
BOB = "bob-customer-test-token-00000000000000"
STAFF = {"x-admin-token": "staff-fixture"}
CUSTOMER = {"Authorization": f"Bearer {ALICE}"}


@contextmanager
def client_at(path, admin_token="staff-fixture"):
    settings = Settings(
        _env_file=None,
        app_env="testing",
        knowledge_profile="headphones_v1",
        database_url=f"sqlite+aiosqlite:///{path.as_posix()}",
        deepseek_api_key="",
        embedding_api_key="",
        redis_url="",
        qdrant_url="",
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        unstructured_enabled=False,
        admin_api_token=admin_token,
        chat_api_tokens={"u_demo": ALICE, "u_other": BOB},
    )
    with TestClient(create_app(settings)) as client:

        async def seed():
            async with client.app.state.container.session_factory.begin() as db:
                await seed_headphone_data(db)

        client.portal.call(seed)
        yield client


def create_ticket(client):
    draft = client.post(
        "/api/v1/chat", headers=CUSTOMER, json={"message": "申请售后 ORD72001 没声音，希望退款"}
    )
    assert draft.status_code == 200
    data = draft.json()
    assert not client.get("/api/v1/support/tickets", headers=CUSTOMER).json()
    confirmed = client.post(
        "/api/v1/chat",
        headers=CUSTOMER,
        json={
            "message": "确认执行",
            "session_id": data["session_id"],
            "confirm_action_id": data["pending_action"]["action_id"],
        },
    )
    assert confirmed.status_code == 200 and not confirmed.json()["error_code"], confirmed.text
    ticket_id = re.search(r"tkt_[a-f0-9]{16}", confirmed.json()["answer"]).group()
    return ticket_id, data


def test_staff_permission_customer_isolation_and_full_review(tmp_path):
    with client_at(tmp_path / "api.db") as client:
        ticket_id, draft = create_ticket(client)
        path = f"/api/v1/admin/support/tickets/{ticket_id}/decision"
        for headers in ({}, CUSTOMER, {"x-admin-token": "wrong"}):
            assert client.get("/api/v1/admin/support/tickets", headers=headers).status_code == 401
            assert (
                client.post(
                    path,
                    headers=headers,
                    json={"expected_version": 1, "decision": "approve", "reason": "review"},
                ).status_code
                == 401
            )
        foreign = {"Authorization": f"Bearer {BOB}"}
        assert (
            client.get(f"/api/v1/support/tickets/{ticket_id}", headers=foreign).status_code == 400
        )
        assert client.get("/api/v1/support/tickets", headers=foreign).json() == []
        assert (
            client.post(
                f"/api/v1/support/tickets/{ticket_id}/withdraw",
                headers=foreign,
                json={"expected_version": 1},
            ).status_code
            == 400
        )
        assert (
            client.get("/api/v1/admin/support/tickets", headers=STAFF).json()[0]["status"]
            == "requested"
        )
        blank = client.post(
            path, headers=STAFF, json={"expected_version": 1, "decision": "reject", "reason": "   "}
        )
        assert blank.status_code == 422
        info = client.post(
            path,
            headers=STAFF,
            json={
                "expected_version": 1,
                "decision": "request_information",
                "reason": "请补充音量检查结果。",
                "actor_id": "forged",
            },
        )
        assert info.status_code == 200
        assert info.json()["events"][-1]["actor_id"] == "staff_admin"
        assert (
            client.post(
                path,
                headers=STAFF,
                json={"expected_version": 1, "decision": "approve", "reason": "stale"},
            ).status_code
            == 409
        )
        assert (
            client.post(
                f"/api/v1/support/tickets/{ticket_id}/information",
                headers=CUSTOMER,
                json={"expected_version": 2, "content": "已经调高音量，仍然没声音。"},
            ).status_code
            == 200
        )
        approved = client.post(
            path,
            headers=STAFF,
            json={"expected_version": 3, "decision": "approve", "reason": "同意进入后续人工处理。"},
        )
        assert approved.status_code == 200 and approved.json()["status"] == "approved"
        own = client.get(f"/api/v1/support/tickets/{ticket_id}", headers=CUSTOMER).json()
        assert own["version"] == 4 and len(own["events"]) == 4
        assert (
            client.post(
                f"/api/v1/support/tickets/{ticket_id}/withdraw",
                headers=CUSTOMER,
                json={"expected_version": 4},
            ).status_code
            == 409
        )


def test_real_application_restart_restores_intake_and_confirmation(tmp_path):
    path = tmp_path / "restart.db"
    with client_at(path) as client:
        first = client.post(
            "/api/v1/chat", headers=CUSTOMER, json={"message": "我要申请售后"}
        ).json()
        session_id = first["session_id"]
    with client_at(path) as client:
        ready = client.post(
            "/api/v1/chat",
            headers=CUSTOMER,
            json={"session_id": session_id, "message": "ORD72002，耳机断连，希望维修"},
        ).json()
        assert ready["pending_action"]
        action_id = ready["pending_action"]["action_id"]
    with client_at(path) as client:
        request = {"session_id": session_id, "message": "确认执行", "confirm_action_id": action_id}
        first = client.post("/api/v1/chat", headers=CUSTOMER, json=request)
        again = client.post("/api/v1/chat", headers=CUSTOMER, json=request)
        assert not first.json()["error_code"], first.text
        assert first.json()["answer"] == again.json()["answer"]
        assert len(client.get("/api/v1/support/tickets", headers=CUSTOMER).json()) == 1


def test_staff_interface_fails_closed_without_configured_token(tmp_path):
    with client_at(tmp_path / "no-staff.db", admin_token="") as client:
        assert client.get("/api/v1/admin/support/tickets").status_code == 401


def test_support_confirmation_over_sse_creates_replayable_ticket(tmp_path):
    with client_at(tmp_path / "sse.db") as client:
        draft = client.post(
            "/api/v1/chat",
            headers=CUSTOMER,
            json={"message": "申请售后 ORD72001 没声音，请人工协助"},
        ).json()
        import json

        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            headers=CUSTOMER,
            json={
                "message": "确认执行",
                "session_id": draft["session_id"],
                "confirm_action_id": draft["pending_action"]["action_id"],
            },
        ) as response:
            events = [
                json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")
            ]
        answer = next(e["data"] for e in events if e["event"] == "answer")
        assert not answer["error_code"] and "待审核" in answer["answer"]
        assert len(client.get("/api/v1/support/tickets", headers=CUSTOMER).json()) == 1


@pytest.mark.parametrize("resolution,amount", [("assistance", None), ("simulated_refund", 5000)])
def test_approved_processing_closure_is_audited_and_idempotent(tmp_path, resolution, amount):
    with client_at(tmp_path / "closure.db") as client:
        ticket_id, _ = create_ticket(client)
        path = f"/api/v1/admin/support/tickets/{ticket_id}"
        command = {
            "expected_version": 3,
            "resolution": resolution,
            "summary": "人工已完成本次处理。",
            "amount_cents": amount,
        }
        assert client.post(path + "/close", headers=CUSTOMER, json=command).status_code == 401
        assert (
            client.post(
                path + "/processing", headers=CUSTOMER, json={"expected_version": 1, "note": "test"}
            ).status_code
            == 401
        )
        assert client.post(path + "/close", headers=STAFF, json=command).status_code == 409
        client.post(
            path + "/decision",
            headers=STAFF,
            json={"expected_version": 1, "decision": "approve", "reason": "进入人工处理。"},
        ).raise_for_status()
        client.post(
            path + "/processing",
            headers=STAFF,
            json={"expected_version": 2, "note": "人工正在核对处理。"},
        ).raise_for_status()
        wrong = {**command, "amount_cents": 10001, "resolution": "simulated_refund"}
        assert client.post(path + "/close", headers=STAFF, json=wrong).status_code == 400
        stale = {**command, "expected_version": 2}
        assert client.post(path + "/close", headers=STAFF, json=stale).status_code == 409
        response = client.post(path + "/close", headers=STAFF, json=command)
        assert response.status_code == 200, response.text
        closed = response.json()
        assert closed["status"] == "closed" and closed["version"] == 4
        assert [e["to_status"] for e in closed["events"]] == [
            "requested",
            "approved",
            "processing",
            "closed",
        ]
        assert closed["outcome"]["simulated"] == (resolution == "simulated_refund")
        repeated = client.post(path + "/close", headers=STAFF, json=command).json()
        assert repeated["outcome"]["reference_id"] == closed["outcome"]["reference_id"]
        assert len(repeated["events"]) == 4
        assert (
            client.post(
                path + "/close", headers=STAFF, json={**command, "summary": "changed"}
            ).status_code
            == 409
        )
        assert (
            client.post(
                path + "/processing", headers=STAFF, json={"expected_version": 4, "note": "reopen"}
            ).status_code
            == 409
        )
        query = client.post(
            "/api/v1/chat", headers=CUSTOMER, json={"message": f"查询申请 {ticket_id} 状态"}
        ).json()["answer"]
        assert "已结单" in query
        if amount:
            assert "【模拟退款】" in query and "无真实资金流转" in query
            natural = client.post(
                "/api/v1/chat", headers=CUSTOMER, json={"message": "我的退款到账了吗"}
            ).json()["answer"]
            assert "【模拟退款】" in natural and "无真实资金流转或实际到账" in natural
        foreign = {"Authorization": f"Bearer {BOB}"}
        assert (
            client.get(f"/api/v1/support/tickets/{ticket_id}", headers=foreign).status_code == 400
        )

        async def unchanged():
            from sqlalchemy import func, select

            from app.repositories.models import OrderRow, RefundRow

            async with client.app.state.container.session_factory() as db:
                return await db.scalar(select(func.count()).select_from(RefundRow)), (
                    await db.get(OrderRow, "ORD72001")
                ).status

        assert client.portal.call(unchanged) == (0, "delivered")


def test_closure_failure_rolls_back_and_retry_has_no_false_success(tmp_path, monkeypatch):
    from app.repositories.support_repository import SupportRepository

    with client_at(tmp_path / "failed-close.db") as client:
        ticket_id, _ = create_ticket(client)
        path = f"/api/v1/admin/support/tickets/{ticket_id}"
        client.post(
            path + "/decision",
            headers=STAFF,
            json={"expected_version": 1, "decision": "approve", "reason": "review"},
        ).raise_for_status()
        client.post(
            path + "/processing", headers=STAFF, json={"expected_version": 2, "note": "start"}
        ).raise_for_status()
        command = {
            "expected_version": 3,
            "resolution": "simulated_refund",
            "summary": "模拟处理",
            "amount_cents": 1000,
        }
        original = SupportRepository._change

        async def fail_after_update(self, *args, **kwargs):
            await original(self, *args, **kwargs)
            raise RuntimeError("injected storage failure")

        with monkeypatch.context() as patch:
            patch.setattr(SupportRepository, "_change", fail_after_update)
            with pytest.raises(RuntimeError):
                client.post(path + "/close", headers=STAFF, json=command)
        current = client.get(f"/api/v1/support/tickets/{ticket_id}", headers=CUSTOMER).json()
        assert current["status"] == "processing" and current["outcome"] is None
        assert current["version"] == 3 and len(current["events"]) == 3
        query = client.post(
            "/api/v1/chat", headers=CUSTOMER, json={"message": f"查询申请 {ticket_id} 状态"}
        ).json()["answer"]
        assert "【模拟退款】" not in query
        assert (
            client.post(path + "/close", headers=STAFF, json=command).json()["status"] == "closed"
        )


@pytest.mark.parametrize(
    "payload",
    [
        {"resolution": "simulated_refund", "amount_cents": None},
        {"resolution": "simulated_refund", "amount_cents": 0},
        {"resolution": "simulated_refund", "amount_cents": 1.5},
        {"resolution": "assistance", "amount_cents": 10},
    ],
)
def test_closure_amount_contract(payload):
    from pydantic import ValidationError

    from app.schemas.support import CloseTicket

    with pytest.raises(ValidationError):
        CloseTicket(expected_version=1, summary="result", **payload)
