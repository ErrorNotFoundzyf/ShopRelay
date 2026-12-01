"""Identify allowlisted shopping preferences and explicit memory commands."""

import re

from app.schemas.memory import DeviceReport, PreferenceChange, PreferenceField

_VALUES: dict[PreferenceField, tuple[str, ...]] = {
    "wear_style": ("头戴式", "入耳式", "半入耳式"),
    "noise_cancellation": ("主动降噪", "不需要降噪"),
}
_SAVE = re.compile(r"^(?:请|麻烦)?(?:帮我)?(?:记住|保存|更新)(?:一下|我的)?[：:\s]*")
_DELETE = re.compile(r"^(?:请|麻烦)?(?:帮我)?(?:忘掉|忘记|删除|清除)(?:我的)?")
_FIELD_LABELS: dict[PreferenceField, str] = {
    "wear_style": "佩戴偏好",
    "noise_cancellation": "降噪偏好",
}


def mentions_preference(text: str, field: PreferenceField) -> bool:
    """Suppress a saved fallback even if the user mentioned conflicting values."""
    return any(value in text for value in _VALUES[field])


def preference_value(text: str, field: PreferenceField) -> str | None:
    """Extract a single explicit condition; overlapping values do not match twice."""
    matches = re.finditer("|".join(sorted(_VALUES[field], key=len, reverse=True)), text)
    values = {
        match.group()
        for match in matches
        if not re.search(r"(?:不是|不要|不想要|不喜欢|不考虑|别选|不选)\s*$", text[: match.start()])
    }
    return next(iter(values)) if len(values) == 1 else None


def preference_command(text: str) -> tuple[PreferenceChange, str] | None:
    """Parse direct, unambiguous save/update/delete commands; never infer consent."""
    text = text.strip().rstrip("。！!")
    if any(marker in text for marker in ("？", "?", "能不能", "如果", "比如", "不要保存")):
        return None
    for field, label in _FIELD_LABELS.items():
        value = preference_value(text, field)
        if value and re.fullmatch(
            r"我(?:平时|通常|一直|现在)?(?:更)?(?:喜欢|偏好|优先选)"
            + re.escape(value)
            + r"(?:耳机)?",
            text,
        ):
            return PreferenceChange(field=field, value=value), f"已保存{label}：{value}。"
    if _DELETE.match(text):
        for field, label in _FIELD_LABELS.items():
            if _DELETE.sub("", text) in (label, label.replace("偏好", "方式")):
                return PreferenceChange(field=field, value=None), f"已删除{label}。"
    if _SAVE.match(text) and not any(word in text for word in ("这次", "暂时", "今天", "不要")):
        payload = _SAVE.sub("", text)
        if re.search(r"[,，;；\n]", payload):
            return None
        candidates = [
            (field, value)
            for field in _VALUES
            if (value := preference_value(payload, field)) is not None
        ]
        if len(candidates) == 1:
            field, value = candidates[0]
            accepted = (
                payload == value
                or bool(
                    re.fullmatch(
                        r"(?:我)?(?:平时|以后|长期|通常)?(?:更)?(?:喜欢|偏好|优先选|优先|用|选)?"
                        + re.escape(value)
                        + r"(?:耳机)?",
                        payload,
                    )
                )
                or payload
                in (f"{_FIELD_LABELS[field]}：{value}", f"{_FIELD_LABELS[field]}:{value}")
            )
            if accepted:
                return (
                    PreferenceChange(field=field, value=value),
                    f"已保存{_FIELD_LABELS[field]}：{value}。本轮明确条件始终优先。",
                )
    return None


_MODEL = r"(?:W[HF]-[A-Z0-9-]+|AirPods(?: Pro)?(?: \d+)?|JBL Tune \d+[A-Z]*)"


def headphone_models(text: str) -> set[str]:
    """Extract catalog model identifiers without inferring personal ownership."""
    return {value.upper() for value in re.findall(_MODEL, text, re.I)}


def device_statement(query: str, *, standalone: bool = False) -> DeviceReport | None:
    """Ground a personal device claim in an affirmative first-person clause."""
    if re.search(r"如果|假如|送给|买给|给朋友|打算|准备买|想买|替别人", query):
        return None
    match = re.match(
        r"^我(?:自己)?(?:现在|平时|一直)?(不再用|在用|用的|买的|买了|买过)"
        r"(?:一副|一款|一个)?(?:耳机)?(?:是|了|的)?\s*(" + _MODEL + r")(?=$|[，,。；;！!\s])",
        query,
        re.I,
    )
    if not match or len(headphone_models(query)) != 1:
        return None
    if standalone and query[match.end() :].strip(" 。！!"):
        return None
    verb, model = match.groups()
    return DeviceReport(
        model=model.upper(),
        relation="purchased" if "买" in verb else "in_use",
        active=verb != "不再用",
    )
