"""Optional tasks distinguish user reports, questions, corrections and closure."""

import json
from pathlib import Path

import pytest

from app.schemas.task import TaskPhase, TroubleshootingTask
from app.tasks.troubleshooting import update_troubleshooting


def ready_task():
    return update_troubleshooting("WH-CH720N 蓝牙连接 Windows 11 没有声音", None).task


@pytest.mark.parametrize(
    "query",
    [
        "你好",
        "谢谢",
        "这款耳机支持蓝牙吗？",
        "WH-CH720N 续航多久？",
        "如果 WH-CH720N 没声音怎么办？",
        "Windows 11",
    ],
)
def test_ordinary_conversation_never_creates_task(query):
    result = update_troubleshooting(query, None)
    assert result.task is None
    assert not result.changed
    assert not result.applies


@pytest.mark.parametrize("query", ["你好", "谢谢", "这款耳机支持什么功能？", "帮我查订单 ORD10001"])
def test_smalltalk_and_other_topics_preserve_existing_task(query):
    current = ready_task()
    result = update_troubleshooting(query, current)
    assert result.task == current
    assert not result.changed
    assert not result.applies


def test_actual_fault_has_typed_user_reported_fields():
    query = "WH-CH720N 蓝牙连接 Windows 11 没有声音"
    result = update_troubleshooting(query, None)
    task = result.task
    assert task.product_model == "WH-CH720N"
    assert task.device_os == "Windows 11"
    assert task.connection_type == "bluetooth"
    assert task.symptom == "no_audio"
    assert task.phase == TaskPhase.DIAGNOSING
    assert task.awaiting_field is None
    assert result.applies and result.changed and not result.reply
    assert all(e.quote in query and e.kind == "user_report" for e in task.evidence.values())


def test_missing_fields_are_completed_without_losing_initial_fault():
    task = update_troubleshooting("耳机没声音", None).task
    assert task.awaiting_field == "product_model"
    task = update_troubleshooting("WH-CH720N", task).task
    assert task.symptom == "no_audio"
    assert task.awaiting_field == "device_os"
    task = update_troubleshooting("Windows 11", task).task
    assert task.awaiting_field == "connection_type"
    task = update_troubleshooting("蓝牙", task).task
    assert task.phase == TaskPhase.DIAGNOSING


def test_attempts_are_explicit_idempotent_and_can_be_corrected():
    task = ready_task()
    task = update_troubleshooting("重新配对已经试过了", task).task
    assert [s.code for s in task.attempted_steps] == ["re_pair"]
    assert update_troubleshooting("重新配对已经试过了", task).task == task
    task = update_troubleshooting("其实没有重新配对过", task).task
    assert task.attempted_steps == []


@pytest.mark.parametrize(
    "query", ["要不要重置耳机？", "我准备重新配对", "还没重置耳机", "如果重新配对没用呢？"]
)
def test_suggestions_plans_negations_are_not_completed_steps(query):
    result = update_troubleshooting(query, ready_task())
    assert result.task.attempted_steps == []


def test_correction_replaces_os_and_invalidates_context_specific_attempts():
    task = update_troubleshooting("已经切换音频输出设备了", ready_task()).task
    assert task.attempted_steps
    result = update_troubleshooting("说错了，不是 Windows 11，是 Mac", task)
    assert result.task.device_os == "macOS"
    assert result.task.task_id == task.task_id
    assert result.task.attempted_steps == []


def test_denial_without_replacement_clears_field_and_asks():
    result = update_troubleshooting("不是 Windows 11", ready_task())
    assert result.task.device_os is None
    assert result.task.awaiting_field == "device_os"
    assert result.reply


def test_frozen_f07_correction_updates_state_without_losing_current_report():
    failure = json.loads(
        Path("eval/dataset/headphones_commerce_v1/failures/F07_negated_os.json").read_text(
            encoding="utf-8"
        )
    )
    prior = TroubleshootingTask.model_validate(failure["prior_task"])
    result = update_troubleshooting(failure["message"], prior)
    assert result.task.device_os == failure["expected_device_os"]
    assert result.task.evidence["device_os"].quote == "iPhone"
    assert [s.code for s in result.task.attempted_steps] == ["restart_device"]
    assert result.task.task_id == prior.task_id
    assert result.changed and result.applies and not result.reply
    assert prior.device_os == "Android"


@pytest.mark.parametrize(
    "query",
    [
        "说错了，不是Android，是iPhone",
        "说错了，是iPhone，不是Android",
        "是iPhone，并非Android",
        "是iPhone，而非Android",
    ],
)
def test_negated_system_is_not_selected_in_either_correction_order(query):
    prior = update_troubleshooting("WH-CH720N Android 蓝牙配不上", None).task
    prior = update_troubleshooting("已经重启过手机", prior).task
    result = update_troubleshooting(query, prior)
    assert result.task.device_os == "iOS"
    assert result.task.attempted_steps == []


def test_connection_correction_also_excludes_denied_value():
    result = update_troubleshooting("是有线，不是蓝牙", ready_task())
    assert result.task.connection_type == "wired"


def test_multiple_denials_without_replacement_clear_field_and_ask():
    result = update_troubleshooting("不是Windows 11，也不是Mac", ready_task())
    assert result.task.device_os is None
    assert result.task.awaiting_field == "device_os" and result.reply


def test_multiple_possible_devices_are_not_guessed():
    task = ready_task()
    result = update_troubleshooting("Windows 11 或者 Mac", task)
    assert result.reply
    assert result.task == task
    assert not result.changed


@pytest.mark.parametrize("query", ["换个耳机", "不是这副耳机"])
def test_new_unknown_device_does_not_inherit_previous_task(query):
    task = update_troubleshooting("重新配对已经试过了", ready_task()).task
    result = update_troubleshooting(query, task)
    assert result.task.task_id != task.task_id
    assert result.task.product_model is None
    assert result.task.device_os is None
    assert result.task.attempted_steps == []
    assert result.task.awaiting_field == "product_model"


@pytest.mark.parametrize("model", ["WH-1000XM5", "AirPods Pro 2"])
def test_unsupported_model_never_uses_current_model_steps(model):
    result = update_troubleshooting(f"不是 WH-CH720N，是 {model}", ready_task())
    assert result.task.product_model != "WH-CH720N"
    assert result.task.device_os is None
    assert result.task.awaiting_field == "product_model"
    assert result.task.phase == TaskPhase.COLLECTING
    assert result.reply


@pytest.mark.parametrize(
    "query,phase", [("已经好了", TaskPhase.RESOLVED), ("停止排查", TaskPhase.CANCELLED)]
)
def test_explicit_closure_and_new_fault_have_separate_task_ids(query, phase):
    original = ready_task()
    closed = update_troubleshooting(query, original).task
    assert closed.phase == phase
    assert not closed.active
    assert update_troubleshooting("你好", closed).task == closed
    next_task = update_troubleshooting("WH-CH720N 蓝牙连接 Windows 11 断连", closed).task
    assert next_task.task_id != original.task_id
    assert next_task.symptom == "intermittent_audio"


@pytest.mark.parametrize("query", ["还没有解决", "如果好了呢？", "是不是已经好了？"])
def test_negated_or_hypothetical_resolution_does_not_close(query):
    assert update_troubleshooting(query, ready_task()).task.active


def test_denied_fault_is_not_selected_over_reported_fault():
    task = update_troubleshooting("WH-CH720N 没有断连，只是没声音", None).task
    assert task.symptom == "no_audio"


def test_microphone_without_sound_is_not_playback_fault():
    assert update_troubleshooting("麦克风没有声音", None).task.symptom == "microphone"


def test_microphone_fault_is_distinct_from_playback():
    assert (
        update_troubleshooting("WH-CH720N 蓝牙连 Windows 11，麦克风没声音", None).task.symptom
        == "microphone"
    )


@pytest.mark.parametrize(
    "report,code",
    [
        ("已经检查耳机线", "check_cable"),
        ("已经选择麦克风", "select_call_device"),
        ("已经远离干扰", "reduce_interference"),
        ("已经设置稳定连接优先", "prioritize_connection"),
    ],
)
def test_explicit_new_corpus_steps_are_recorded(report, code):
    task = update_troubleshooting("WH-CH720N 蓝牙连接 Windows 11 没声音", None).task
    result = update_troubleshooting(report, task)
    assert [s.code for s in result.task.attempted_steps] == [code]
