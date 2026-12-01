"""Route explicit memory operations and resolve historical references before clarification."""

import logging
import re
from datetime import date, timedelta
from unicodedata import normalize

from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.enums import IntentLabel
from app.core.request_scope import get_db_session
from app.core.time import utcnow
from app.memory.episode_index import EpisodeIndex
from app.memory.preference import device_statement, headphone_models, preference_command
from app.repositories.memory_repository import MemoryRepository
from app.schemas.memory import EpisodeKind, MemoryEpisode
from app.schemas.support import STATUS_LABELS

logger = logging.getLogger(__name__)
_HISTORY = re.compile(
    r"上次|之前|以前|曾经|历史|上回|此前|那次|旧工单|试过哪些|没试过|做过哪些|"
    r"(?:最近|过去|近)\s*\d{1,4}\s*天|\d{4}-\d{2}-\d{2}"
)
_PRODUCT = re.compile(
    r"对比|比较|推荐(?:过|的)?|哪两款|哪几款|那款|那两款|那几款|那[一二三四五1-5]款"
)
_SUPPORT = re.compile(r"售后|工单|tkt_|退货申请|补充了|受理|退款申请", re.I)
_TASK = re.compile(r"排障|断连|跳音|没声音|重置|配对|麦克风|连接老掉|掉线|试过|试了|耳机线")
_EXACT = re.compile(
    r"(?<![A-Za-z0-9-])(?:ORD\d+|tkt_[a-f0-9]{16}|WH-[A-Z0-9-]+|SKU-[A-Z0-9-]+)(?![A-Za-z0-9-])",
    re.I,
)
_ORDINAL = re.compile(r"第([一二三四五六七八九1-9])(?:款|个商品|个(?:产品|耳机)?)")
_CURRENT_ACTION = re.compile(
    r"(?:现在|目前).{0,10}(?:状态|进度|能退|有货|价格)|能退吗|能不能退|还有货|"
    r"换个|下一步|还能怎么"
)
_PRODUCT_FOLLOWUP = re.compile(
    r"保修|质保|退换|运费|多少钱|价格|有货|库存|适合|支持|兼容|怎么用|怎么配对"
)
_MUTATION = re.compile(
    r"(?:请|帮我|我要)(?:取消|申请退款|申请退货|退款|退货|撤回|提交|补充)|"
    r"^(?:取消订单|撤回|补充\s*tkt_|提交|申请退款|申请退货)"
)
_SEMANTIC = re.compile(r"提过|描述|说过|类似|提到|印象|好像|哪次|我记得|的问题")
_MEMORY_LOOKUP = re.compile(
    r"哪|什么|怎么|为何|为什么|查|找|记得|说过|提过|没试过|下一步|还能|换个|那两款|现在|状态|结果|有货|能退|进度"
)
_RECENT = re.compile(r"上次|上回|最近一次")
_DIGITS = dict(zip("一二三四五六七八九", range(1, 10), strict=True))


def _kind(query: str, exact: str | None) -> EpisodeKind | None:
    if _SUPPORT.search(query) or (exact and exact.lower().startswith(("tkt_", "ord"))):
        return "support"
    if _PRODUCT.search(query) or (exact and exact.startswith("SKU-")):
        return "products"
    if _TASK.search(query) or (exact and exact.startswith("WH-")):
        return "troubleshooting"
    return None


def _ordinal(query: str) -> int | None:
    slots = {match.group(1) for match in _ORDINAL.finditer(query)}
    if len(slots) != 1 or "届" in query:
        return None
    slot = slots.pop()
    return int(slot) if slot.isascii() else _DIGITS[slot]


def _time_range(query: str, events: list[MemoryEpisode]) -> list[MemoryEpisode]:
    day = re.search(r"(\d{4}-\d{2}-\d{2})", query)
    if day:
        try:
            wanted = date.fromisoformat(day.group(1))
        except ValueError:
            return []
        return [event for event in events if event.occurred_at.date() == wanted]
    window = re.search(r"(?:最近|过去|近)\s*(\d{1,4})\s*天", query)
    if window:
        start = (utcnow() - timedelta(days=int(window.group(1)))).date()
        return [event for event in events if event.occurred_at.date() >= start]
    return events


def _explicit_object(query: str) -> str | None:
    matches = {
        value.lower() if value.lower().startswith("tkt_") else value.upper()
        for value in _EXACT.findall(query)
    }
    return next(iter(matches)) if len(matches) == 1 else None


def _history_line(event: MemoryEpisode) -> str:
    text = event.text
    if event.kind == "support":
        prefix, separator, comment = text.partition("；")
        if separator:
            for status, label in STATUS_LABELS.items():
                prefix = prefix.replace(status, label)
            text = prefix + separator + comment
    return f"- {event.occurred_at.date()}：{text}"


async def _recall_events(
    state: AgentState, *, settings: Settings, index: EpisodeIndex | None
) -> dict:
    """Handle authorized memory-only queries or provide context to the normal workflow."""
    query = normalize("NFKC", state["user_query"]).strip()
    user_id = state["user_id"]
    can_use_private_memory = user_id in settings.chat_api_tokens
    preference = preference_command(query)
    if preference:
        if not can_use_private_memory:
            return {"memory_reply": "请登录后再保存、修改或删除跨会话偏好。"}
        change, reply = preference
        return {"memory_reply": reply, "preference_change": change}
    intent = state.get("intent")
    needs = intent.memory_needs if intent else []
    history_kind = next(
        (kind for kind in ("support", "products", "troubleshooting") if kind in needs), None
    )
    if history_kind is None and re.search(r"又.*(?:断|掉线)|换个.*(?:办法|方法)|以前没试过", query):
        history_kind = "troubleshooting"
    explicit_history = bool(_HISTORY.search(query))
    cross_session = explicit_history or bool(history_kind)
    ordinal = _ordinal(query)
    if len(set(_ORDINAL.findall(query))) > 1:
        return {}
    if _MUTATION.search(query):
        return {}
    if (
        ordinal is not None
        and not cross_session
        and (state.get("recent_products") or "刚才" in query or "款" in query)
    ):
        products = state.get("recent_products") or []
        if ordinal > len(products):
            return {"memory_reply": "无法从本会话的展示列表确定商品，请提供名称或型号。"}
        product = products[ordinal - 1]
        explicit = _explicit_object(query)
        aliases = {product.sku.upper(), *(value.upper() for value in _EXACT.findall(product.name))}
        if explicit and explicit not in aliases:
            return {"memory_reply": "序号指向的商品与本轮提供的标识不同，请确认要查哪款。"}
        return {
            "resolved_product_query": f"{query}（所指商品：{product.name}，SKU：{product.sku}）",
            "referenced_product": product,
        }

    if (
        not cross_session
        or not can_use_private_memory
        or not (history_kind or _MEMORY_LOOKUP.search(query))
    ):
        return {}
    exact = _explicit_object(query)
    kind = _kind(query, exact) or history_kind
    if not exact and kind == "troubleshooting":
        exact = state.get("profile_model") or None
    if len({value.upper() for value in _EXACT.findall(query)}) > 1:
        return {"memory_reply": "请指定一个历史对象或一份历史对比记录。"}
    lookup = intent.normalized_query if intent and intent.normalized_query else query
    live = bool(
        (history_kind and not explicit_history)
        or (
            kind == "products"
            and (state.get("profile_preferences") or _PRODUCT_FOLLOWUP.search(lookup))
            and "当时" not in query
        )
        or _CURRENT_ACTION.search(query)
        or (
            kind == "support"
            and re.search(r"进度|到账|目前状态|当前状态", lookup)
            and "当时" not in query
        )
    )
    current_task = state.get("task")
    if (
        kind == "troubleshooting"
        and live
        and current_task is not None
        and current_task.active
        and current_task.attempted_steps
        and (exact is None or current_task.product_model == exact)
        and not explicit_history
    ):
        return {}

    events = _time_range(
        query, await MemoryRepository(get_db_session()).episodes(user_id, kind, exact)
    )
    case_count = len({event.group_id or event.object_id for event in events})
    semantic = (
        not exact
        and (kind is None or bool(_SEMANTIC.search(query)) or bool(intent and intent.memory_query))
    ) or (kind == "troubleshooting" and case_count > 1 and bool(history_kind))
    if semantic and events:
        ranked = (
            await index.recall(user_id, (intent.memory_query if intent else "") or query, events)
            if index
            else None
        )
        if ranked is not None:
            fresh = _time_range(
                query, await MemoryRepository(get_db_session()).episodes(user_id, kind, exact)
            )
            by_id = {event.episode_id: event for event in fresh}
            events = [by_id[episode_id] for episode_id in ranked if episode_id in by_id]
        else:
            return {
                "memory_reply": "历史语义检索暂不可用，请提供商品型号、工单号或订单号以精确查询。"
            }
    if not events:
        if not explicit_history and live:
            return {}
        return {"memory_reply": "没有找到能核对的历史记录，请补充型号、工单号或时间。"}
    if kind == "troubleshooting" and live and current_task and current_task.active:
        required = {
            "device_os": current_task.device_os,
            "connection_type": current_task.connection_type,
            "symptom": current_task.symptom,
        }
        if exact is None or exact == current_task.product_model:
            events = [
                event
                for event in events
                if (
                    current_task.product_model is None
                    or current_task.product_model == event.object_id
                )
                and all(
                    value is None or getattr(event, field) == value
                    for field, value in required.items()
                )
            ]
            if not events:
                return {}
    if kind == "support":
        if "补充" in query and any(word in query for word in ("什么", "哪些", "内容")):
            events = [event for event in events if event.event_type == "supplement"]
        elif any(word in query for word in ("没受理", "没通过", "被拒", "拒绝")):
            events = [event for event in events if event.event_type == "rejected"]
        if not events:
            return {"memory_reply": "没有找到符合条件的历史工单记录，请核对工单号。"}
    object_keys = {(event.kind, event.group_id or event.object_id) for event in events}
    if len(object_keys) > 1:
        if _RECENT.search(query) and not semantic and not exact:
            latest = max(events, key=lambda event: event.occurred_at)
            events = [
                event
                for event in events
                if (event.kind, event.group_id or event.object_id)
                == (latest.kind, latest.group_id or latest.object_id)
            ]
        elif exact and kind == "troubleshooting" and live and not semantic:
            latest = events[0]
            events = [event for event in events if event.group_id == latest.group_id]
        else:
            return {"memory_reply": "找到多个可能的历史对象，请补充型号、工单号或时间。"}
    selected = events[:5]
    logger.info("memory_episodes_selected", extra={"count": len(selected), "semantic": semantic})
    if live:
        if selected[0].kind == "support":
            return {
                "memory_ticket_id": selected[0].object_id,
            }
        if selected[0].kind == "products":
            products = selected[0].products
            if ordinal is not None:
                if ordinal > len(products):
                    return {"memory_reply": "历史展示列表中没有这个序号，请核对商品。"}
                products = [products[ordinal - 1]]
            elif len(products) > 1 and re.search(r"那款|那一款|那副|那一副", query):
                return {"memory_reply": "上次展示了多款商品，请告诉我是第几款或提供型号。"}
            names = "、".join(f"{product.name}（{product.sku}）" for product in products)
            update: dict = {"resolved_product_query": f"{query}（所指商品：{names}）"}
            if len(products) == 1:
                update["referenced_product"] = products[0]
            return update
        return {
            "resolved_product_query": f"{query}（所指型号：{selected[0].object_id}）",
            "memory_episodes": selected,
        }
    return {
        "memory_reply": "找到以下历史记录（不是当前状态）：\n"
        + "\n".join(_history_line(event) for event in selected),
        "memory_episodes": selected,
    }


async def layered_memory_node(
    state: AgentState, *, settings: Settings, index: EpisodeIndex | None
) -> dict:
    """Read owner-scoped profile fields and events required by this turn."""
    if (analysis := state.get("intent")) and (
        analysis.subrequests or analysis.label == IntentLabel.OUT_OF_SCOPE
    ):
        return {}
    if state["user_id"] not in settings.chat_api_tokens:
        return await _recall_events(state, settings=settings, index=index)
    raw = state["user_query"]
    intent = state.get("intent")
    needs = set(intent.memory_needs if intent else [])
    relation = (
        "purchased" if "purchased" in needs or re.search(r"我买的|我买过的", raw) else "in_use"
    )
    lookup = intent.normalized_query if intent and intent.normalized_query else raw
    personal = bool(
        needs & {"in_use", "purchased"}
        or re.search(r"我(?:自己)?(?:的|那副|用的|买的).*?耳机", raw)
    )
    report = device_statement(raw)
    updates: dict = {}
    if report:
        updates["device_change"] = report
    repo = MemoryRepository(get_db_session())
    prefs = {}
    if "佩戴偏好" in raw:
        needs.add("wear_style")
    if "降噪偏好" in raw:
        needs.add("noise_cancellation")
    for field in ("wear_style", "noise_cancellation"):
        if field in needs:
            if value := await repo.preference(state["user_id"], field):
                prefs[field] = value
    if prefs:
        updates["profile_preferences"] = prefs
    if re.fullmatch(r"(?:记得)?我的(?:佩戴|降噪)偏好(?:是什么|呢|吗)[？?。]?", raw):
        return {
            "memory_reply": "已保存：" + "、".join(prefs.values())
            if prefs
            else "没有找到已保存的这项偏好。"
        }
    if personal and not headphone_models(raw):
        task = state.get("task")
        local_reports = {
            r.model: r.active
            for m in state.get("messages", [])
            if m.role == "user" and (r := device_statement(m.content)) and r.relation == relation
        }
        local = {model for model, active in local_reports.items() if active}
        if task and task.active and task.product_model and _TASK.search(raw):
            local = {task.product_model}
        models = sorted(local) or await repo.device_models(state["user_id"], relation)
        if not models and relation == "in_use":
            purchases = await repo.device_models(state["user_id"], "purchased")
            if purchases:
                return {
                    **updates,
                    "memory_reply": "你当前使用的是已购耳机里的哪一款？" + "、".join(purchases),
                }
        if len(models) > 1:
            return {**updates, "memory_reply": "你指的是哪一副耳机？" + "、".join(models)}
        if models:
            if re.search(
                r"(?:什么|哪[一款个]+)(?:型号|耳机)|(?:型号|耳机)(?:是|叫)(?:什么|哪[一款个]+)", raw
            ):
                return {
                    **updates,
                    "memory_reply": f"本人的{'已购' if relation == 'purchased' else '在用'}设备记录中是 {models[0]}。",
                }
            updates["profile_model"] = models[0]
            updates["resolved_product_query"] = f"{lookup}（所指耳机：{models[0]}）"
    recalled = await _recall_events({**state, **updates}, settings=settings, index=index)
    if not recalled and report and device_statement(raw, standalone=True):
        recalled = {"memory_reply": f"已记录你报告的耳机信息：{report.model}。"}
    return {**updates, **recalled}
