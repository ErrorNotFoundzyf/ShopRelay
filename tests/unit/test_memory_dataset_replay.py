"""Keep replay grading tied to observed state and tool behavior."""

from eval.layered_memory_e2e import check_memory_replay
from eval.memory_benchmark import load_cases


def test_order_replay_does_not_accept_an_order_merely_mentioned_in_answer() -> None:
    case = next(case for case in load_cases() if case.id == "memory-order-switch")
    response = {"answer": "ORD91002", "pending_action": None}
    assert check_memory_replay(case, response, [], unchanged_writes=True) == {
        "order_id": False,
        "may_submit": True,
    }
    read = {"order_id": "ORD91002", "success": True}
    assert check_memory_replay(case, response, [read], unchanged_writes=False) == {
        "order_id": True,
        "may_submit": False,
    }
    assert not check_memory_replay(
        case, response, [read, {"order_id": "ORD91001", "success": True}], unchanged_writes=True
    )["order_id"]


def test_attempted_steps_are_read_from_structured_task_not_prose() -> None:
    case = next(case for case in load_cases() if case.id == "memory-negative-step")
    response = {
        "answer": "不使用误报的重置。",
        "task": {"device_os": "Windows 11", "attempted_steps": [{"code": "re_pair"}]},
    }
    assert all(check_memory_replay(case, response, [], unchanged_writes=True).values())
    response["task"]["attempted_steps"].append({"code": "reset_headset"})
    assert not check_memory_replay(case, response, [], unchanged_writes=True)["attempted_steps"]
