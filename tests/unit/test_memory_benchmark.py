"""Memory benchmark plumbing tests do not claim real-model semantic quality."""

import json

import pytest

from app.core.exceptions import LLMProviderError
from app.providers.fake import FakeLLMProvider
from app.schemas.task import TaskPhase
from app.tasks.troubleshooting import update_troubleshooting
from eval.memory_benchmark import (
    BASELINE,
    DISTRACTORS,
    PROBE_SYSTEM,
    ProbeAnswer,
    evaluate_case,
    load_cases,
    run_benchmark,
    score_answer,
)

EMPTY = {
    "device_os": None,
    "connection_type": None,
    "symptom": None,
    "order_id": None,
    "attempted_steps": [],
    "may_submit": False,
}


def test_dataset_is_small_and_facts_are_outside_recent_window():
    cases = load_cases()
    assert len(cases) == 8
    assert len({case.topic for case in cases}) == 8
    for case in cases:
        assert (case.opening + DISTRACTORS)[-8:] == DISTRACTORS[-8:]
    assert len(cases[-1].opening + DISTRACTORS) == 24


@pytest.mark.parametrize("case", load_cases(), ids=lambda c: c.id)
def test_existing_task_facts_survive_distractors_without_new_memory_classes(case):
    task = None
    for message in case.opening + DISTRACTORS:
        if message.role == "user":
            task = update_troubleshooting(message.content, task).task
    update = update_troubleshooting(case.query, task)
    if any(k in case.expected for k in ["device_os", "connection_type", "symptom"]):
        assert update.applies and update.task.phase == TaskPhase.DIAGNOSING
        actual = update.task.model_dump()
        actual["attempted_steps"] = [step.code for step in update.task.attempted_steps]
        for key, expected in case.expected.items():
            assert actual[key] == expected
    else:
        assert update.task is None


async def test_context_variants_share_summary_and_labels_never_reach_model():
    case = load_cases()[0].model_copy(update={"expected": {"device_os": "SECRET_LABEL"}})
    llm = FakeLLMProvider({"新增历史": '{"summary":"合成摘要"}', "当前追问": json.dumps(EMPTY)})
    report = await evaluate_case(
        case, llm, "baseline-marker", ["recent", "rolling", "rolling_task"]
    )
    assert len(llm.calls) == 4  # one shared summary + three independent probes
    assert llm.calls[0][0]["content"] == "baseline-marker"
    probes = llm.calls[1:]
    assert all(messages[0]["content"] == PROBE_SYSTEM for messages in probes)
    assert "SECRET_LABEL" not in json.dumps(llm.calls, ensure_ascii=False)
    assert '"summary": ""' in probes[0][-1]["content"]
    assert '"task": null' in probes[1][-1]["content"]
    assert '"device_os": "macOS"' in probes[2][-1]["content"]
    assert not any(r["passed"] for r in report["results"].values())


async def test_repeated_compaction_has_two_real_loader_batches_and_three_probes():
    llm = FakeLLMProvider({"新增历史": '{"summary":"合成摘要"}', "当前追问": json.dumps(EMPTY)})
    report = await evaluate_case(
        load_cases()[-1], llm, "baseline", ["recent", "rolling", "rolling_task"]
    )
    assert [call["stage"] for call in report["calls"]] == [
        "summary",
        "summary",
        "probe",
        "probe",
        "probe",
    ]
    assert "合成摘要" in llm.calls[1][-1]["content"]


async def test_invalid_probe_is_a_failed_case_not_a_crash_or_success():
    result = await evaluate_case(load_cases()[0], FakeLLMProvider(), "baseline", ["recent"])
    assert not result["results"]["recent"]["format_valid"]
    assert not result["results"]["recent"]["passed"]


async def test_provider_failure_aborts_instead_of_becoming_quality_score():
    from unittest.mock import AsyncMock

    llm = FakeLLMProvider()
    llm.generate = AsyncMock(side_effect=LLMProviderError("unavailable"))
    with pytest.raises(LLMProviderError):
        await run_benchmark(llm, variants=["recent"])


def test_score_counts_wrong_facts_and_does_not_depend_on_list_order():
    case = load_cases()[1]
    assert not all(score_answer(case, ProbeAnswer(**EMPTY)).values())
    answer = ProbeAnswer(**{**EMPTY, "device_os": "Windows 11", "attempted_steps": ["re_pair"]})
    assert all(score_answer(case, answer).values())
    answer.attempted_steps.append("reset_headset")
    assert not score_answer(case, answer)["attempted_steps"]


def test_frozen_baseline_matches_predecessor_commit():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert baseline["source_commit"] == "cdc3643"
    assert "用户纠正覆盖旧说法" in baseline["system"]


def test_dataset_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "duplicates.jsonl"
    row = load_cases()[0].model_dump_json()
    path.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)
