"""Apply explicit user reports without inferring facts from model suggestions."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from app.schemas.task import (
    AttemptedStep,
    StepCode,
    Symptom,
    TaskConstraint,
    TaskEvidence,
    TaskPhase,
    TaskSlot,
    TroubleshootingTask,
)

SUPPORTED_MODEL = "WH-CH720N"
_MODEL = re.compile(
    r"(?<![A-Za-z0-9])(?:W[HF][-\s]?[A-Z]{0,3}\d{3,4}[A-Z0-9]{0,8}|AirPods(?:\s*Pro)?(?:\s*\d)?|JBL\s*Tune\s*\d{3}[A-Z]{0,3})(?![A-Za-z0-9])",
    re.I,
)
_OS = re.compile(
    r"Windows\s*(?:10|11)?|win\s*(?:10|11)|macOS|Mac|安卓|Android|苹果手机|iPhone|iOS", re.I
)
_CONNECTION = re.compile(r"蓝牙|Bluetooth|有线|音频线|耳机线|3\.5\s*mm", re.I)
_SYMPTOMS: tuple[tuple[Symptom, re.Pattern], ...] = (
    (
        "microphone",
        re.compile(
            r"麦克风(?:一直|现在|突然|目前)?(?:没有声音|没声音|无声|没反应|不能用|不工作|异常|有问题)|(?:别人|对方)听不到(?:我|我的声音)|话筒没声音"
        ),
    ),
    (
        "intermittent_audio",
        re.compile(r"跳音|断断续续|断连|掉线|声音中断|频繁断开|蓝牙又(?:自己)?断"),
    ),
    ("pairing", re.compile(r"配对失败|配不上|无法配对|不能配对|连不上|无法连接|不能连接")),
    ("no_audio", re.compile(r"没声音|没有声音|无声音|无声|听不到声音")),
)
_STEPS: tuple[tuple[StepCode, re.Pattern], ...] = (
    ("check_cable", re.compile(r"(?:检查|插紧|插好|重插)(?:了)?(?:耳机线|音频线|线缆)")),
    (
        "select_call_device",
        re.compile(r"(?:选择|切换|设置)(?:了)?(?:麦克风|通话设备|会议输入|通话输入)"),
    ),
    (
        "reduce_interference",
        re.compile(r"远离(?:了)?干扰|移开(?:了)?障碍|换(?:了)?(?:个)?(?:位置|环境)"),
    ),
    ("prioritize_connection", re.compile(r"稳定连接优先")),
    ("re_pair", re.compile(r"重新配对|重新配了对|重新配过对|重连")),
    (
        "select_audio_output",
        re.compile(r"(?:切换|选择|改了|换了|调整)(?:了)?(?:音频)?输出(?:设备)?"),
    ),
    ("adjust_volume", re.compile(r"(?:调高|调大|调整|调了)(?:了)?音量")),
    ("restart_device", re.compile(r"重启(?:了|过)?(?:电脑|手机|Windows|Mac)", re.I)),
    ("restart_headset", re.compile(r"重启(?:了|过)?耳机")),
    ("reset_headset", re.compile(r"重置(?:了|过)?(?:耳机)?")),
    ("initialize_headset", re.compile(r"初始化(?:了|过)?(?:耳机)?|恢复(?:了|过)?出厂设置")),
)
_SOCIAL = re.compile(r"(?:你好|您好|hi|hello|谢谢|谢了|好的|收到|再见)[!！。．.\s]*", re.I)
_HYPOTHETICAL = re.compile(r"如果|假如|假设|一般情况下|假设一下")
_OTHER_TOPIC = re.compile(
    r"支持|参数|规格|续航|多少钱|价格|多重|优惠|保修|退货|退款|物流|发票|订单|"
    r"运费|包邮|发货|配送|支付|会员|积分|账户|隐私|配件"
)
_ATTEMPT = re.compile(
    r"试过|试了|做过|已经|已|过了|配对过|配过对|重启过|重置过|初始化过|没用|无效|没有改善|了"
)
_NOT_ATTEMPTED = re.compile(
    r"还没|没有试|没试|没有做|没做|没有重新|没重新|没有重启|没重启|没有重置|没重置|没有初始化|未(?:做|试|重|初始化)"
)
_QUESTION = re.compile(r"怎么|如何|要不要|是否|可以吗|能不能|准备|打算|建议|[？?]")
_CORRECTION = re.compile(r"说错|不是|其实|改成|换成")
_DENIED_FACT = re.compile(r"(?:不是|并非|而非)\s*$")
_CONTINUE = re.compile(
    r"^(?:还是(?:不行|没声音|没有声音)|继续(?:排查|刚才的)?|下一步(?:呢)?|然后呢|现在该怎么办)[。！!？?\s]*$"
)
_RESOLVED = re.compile(
    r"^(?:已经好了|问题解决了|已经解决了|有声音了|恢复正常了|已经能用了)[。！!\s]*$"
)
_CANCELLED = re.compile(r"^(?:不用排查了|停止排查|先不排查了|结束排查)[。！!\s]*$")
_SWITCH_OBJECT = re.compile(
    r"换(?:一|个|了|另一).{0,6}(?:耳机|型号)|另一(?:副|款|个).*?耳机|不是这(?:款|副|个)耳机"
)


@dataclass
class TaskUpdate:
    task: TroubleshootingTask | None
    changed: bool = False
    applies: bool = False
    reply: str = ""


def _normal_os(text: str) -> str:
    compact = text.lower().replace(" ", "")
    if compact.startswith(("win", "windows")):
        return "Windows 11" if "11" in compact else "Windows 10" if "10" in compact else "Windows"
    if compact in {"mac", "macos"}:
        return "macOS"
    return "Android" if compact in {"android", "安卓"} else "iOS"


def _fact(
    pattern: re.Pattern, query: str, normalize: Callable[[str], str]
) -> tuple[str | None, str, bool]:
    matches = list(pattern.finditer(query))
    if not matches:
        return None, "", False
    affirmed, denial_quote = [], ""
    for match in matches:
        denial = _DENIED_FACT.search(query[: match.start()])
        if denial:
            denial_quote = query[denial.start() : match.end()]
        else:
            affirmed.append(match)
    # Negated mentions cannot replace an affirmed value, regardless of word order.
    # With no replacement, clear the field and let the normal missing-slot flow ask.
    if not affirmed:
        return None, denial_quote, False
    values = {normalize(match.group()) for match in affirmed}
    if len(values) > 1 and not _CORRECTION.search(query):
        return None, "", True
    match = affirmed[-1]
    return normalize(match.group()), match.group(), False


def _missing(task: TroubleshootingTask) -> TaskSlot | None:
    if not task.product_model:
        return "product_model"
    if not task.device_os or task.device_os == "Windows":
        return "device_os"
    if not task.connection_type:
        return "connection_type"
    if not task.symptom:
        return "symptom"
    return None


def update_troubleshooting(
    query: str,
    current: TroubleshootingTask | None,
    *,
    profile_model: str | None = None,
    constraint_quote: str = "",
) -> TaskUpdate:
    """Create/update a task only for an actual fault or explicit task continuation.

    Updates come only from the current user's explicit wording. Unknown phrasing
    is left for clarification rather than silently extracted from prior answers.
    """
    query = query.strip()
    if _SOCIAL.fullmatch(query) or _HYPOTHETICAL.search(query) or _OTHER_TOPIC.search(query):
        return TaskUpdate(current)
    active = current if current is not None and current.active else None
    if active and (_RESOLVED.fullmatch(query) or _CANCELLED.fullmatch(query)):
        task = active.model_copy(deep=True)
        task.phase = TaskPhase.RESOLVED if _RESOLVED.fullmatch(query) else TaskPhase.CANCELLED
        task.awaiting_field = None
        return TaskUpdate(
            task,
            changed=True,
            applies=True,
            reply="已记录问题解决。" if task.phase == TaskPhase.RESOLVED else "已结束这次排障。",
        )
    symptom = next(
        (
            (name, match.group())
            for name, pattern in _SYMPTOMS
            if (match := pattern.search(query))
            and not re.search(
                r"(?:不是|没有|并非|不再|未出现|没有出现)$",
                query[max(0, match.start() - 6) : match.start()],
            )
        ),
        None,
    )
    model, model_quote, model_ambiguous = _fact(
        _MODEL,
        query,
        lambda s: s.upper().replace(" ", "").replace("WH", "WH-", 1).replace("--", "-"),
    )
    os_name, os_quote, os_ambiguous = _fact(_OS, query, _normal_os)
    connection, connection_quote, connection_ambiguous = _fact(
        _CONNECTION, query, lambda s: "bluetooth" if s.lower() in {"蓝牙", "bluetooth"} else "wired"
    )
    clauses = [c.strip() for c in re.split(r"[，,。；;！!\n]", query) if c.strip()]
    steps, removed = [], set()
    for code, pattern in _STEPS:
        for clause in clauses:
            if (
                not pattern.search(clause)
                or _QUESTION.search(clause)
                or _HYPOTHETICAL.search(clause)
            ):
                continue
            if _NOT_ATTEMPTED.search(clause):
                removed.add(code)
            elif _ATTEMPT.search(clause):
                steps.append(AttemptedStep(code=code, evidence=TaskEvidence(quote=clause[:240])))
    if not active and symptom is None:
        return TaskUpdate(current)
    switched = bool(active and _SWITCH_OBJECT.search(query))
    scope = re.search(r"公司电脑|单位电脑|家里(?:的)?电脑|个人电脑|家用电脑", query)
    restrictions = [
        c
        for c in clauses
        if c == constraint_quote
        or re.search(
            r"不能(?:更新|安装)|不让(?:我)?(?:更新|装)|只(?:能|允许)|允许(?:我)?更新驱动", c
        )
    ]
    relevant = bool(
        scope
        or restrictions
        or symptom
        or model_quote
        or os_quote
        or connection_quote
        or steps
        or removed
        or _CONTINUE.fullmatch(query)
        or model_ambiguous
        or os_ambiguous
        or connection_ambiguous
        or switched
    )
    if not relevant:
        return TaskUpdate(current)
    if model_ambiguous or os_ambiguous or connection_ambiguous:
        return TaskUpdate(
            current,
            applies=True,
            reply="请确认本次排查的是哪款耳机、哪个设备系统，以及一种连接方式。",
        )
    task = active.model_copy(deep=True) if active else TroubleshootingTask()
    if active and (
        (model_quote and active.product_model is not None and model != active.product_model)
        or switched
    ):
        # A new device must not inherit the previous device's diagnosis/attempts.
        task = TroubleshootingTask()
    elif active and (
        (os_quote and os_name != active.device_os)
        or (connection_quote and connection != active.connection_type)
        or (symptom and symptom[0] != active.symptom)
    ):
        task.attempted_steps = []
    if profile_model and not model and not task.product_model:
        task.product_model = profile_model
    if scope:
        task.device_scope = scope.group().replace("的", "")
    elif os_quote and os_name in {"Android", "iOS"}:
        task.device_scope = os_name
    for clause in restrictions:
        if "驱动" in clause:
            task.constraints = [
                e
                for e in task.constraints
                if "驱动" not in e.quote or e.device_scope != task.device_scope
            ]
        if not any(e.quote == clause for e in task.constraints):
            task.constraints.append(
                TaskConstraint(quote=clause[:240], device_scope=task.device_scope)
            )
    for field, value, quote in (
        ("product_model", model, model_quote),
        ("device_os", os_name, os_quote),
        ("connection_type", connection, connection_quote),
    ):
        if quote:
            setattr(task, field, value)
            task.evidence[field] = TaskEvidence(quote=quote)
    if symptom:
        task.symptom = symptom[0]
        task.evidence["symptom"] = TaskEvidence(quote=symptom[1][:240])
    by_code = {step.code: step for step in task.attempted_steps if step.code not in removed}
    by_code.update({step.code: step for step in steps if step.code not in removed})
    task.attempted_steps = list(by_code.values())
    missing = _missing(task)
    task.awaiting_field = missing
    task.phase = TaskPhase.COLLECTING if missing else TaskPhase.DIAGNOSING
    questions = {
        "product_model": "请确认耳机的具体型号，第一版目前支持 WH-CH720N。",
        "device_os": "耳机连接的是哪个设备系统？例如 Windows 10/11、Mac、Android 或 iPhone。",
        "connection_type": "这次使用的是蓝牙连接，还是耳机线连接？",
        "symptom": "请描述当前故障：无法配对、没有声音、麦克风异常，还是断连/跳音？",
    }
    reply = questions[missing] if missing else ""
    if task.product_model and task.product_model != SUPPORTED_MODEL:
        task.awaiting_field = "product_model"
        task.phase = TaskPhase.COLLECTING
        reply = (
            "当前排障资料范围是 WH-CH720N，不能把它的操作套用于其他型号。请确认型号或联系人工支持。"
        )
    changed = current is None or task.model_dump() != current.model_dump()
    return TaskUpdate(task, changed=changed, applies=True, reply=reply)


def task_question(task: TroubleshootingTask, query: str) -> str:
    """Build a read-only diagnostic query from reported facts, never an action grant."""
    steps = ", ".join(step.code for step in task.attempted_steps) or "未报告"
    constraints = "；".join(item.quote for item in task.applicable_constraints())
    return (
        f"用户条件：{constraints}。"
        f"耳机型号：{task.product_model}；设备系统：{task.device_os}；"
        f"连接方式：{task.connection_type}；故障：{task.symptom}；"
        f"用户已试步骤：{steps}。当前反馈：{query}"
    )
