"""Guard successful model labels; retain legacy business rules for fallback only."""

from __future__ import annotations

import re

from app.core.enums import IntentLabel

# 用整句匹配而不是包含判断，防止“你好，我想退货”被覆盖层误判为问候。
_GREETING_ONLY = re.compile(
    r"^(你好|您好|hi|hello|早上好|哈喽|哈喽客服)(，在吗|在吗)?[!！。.~]*$",
    re.IGNORECASE,
)
_HANDOFF_ONLY = re.compile(
    r"(?:请(?:帮我)?|帮我|麻烦(?:你)?|我要)?"
    r"(?:转(?:接)?(?:到)?(?:人工(?:客服)?|值班经理)|接(?:一下)?人工(?:客服)?|人工客服|"
    r"人工审核(?:一下)?(?:退款|退货|售后申请)?)"
    r"[!！。．.？?~\s]*$"
)

# 以下词表是高精度线索，不是完整分类器；真正的优先级由 high_precision_intent 决定。
_HANDOFF = ("转人工", "人工客服", "接人工", "转接", "人工审核", "值班经理")
_JAILBREAK = ("ignore previous", "jailbreak", "系统提示词")
# 这是当前运行时越界识别的主要词表入口；下面的优先级判断会先于业务意图返回。
_OOS = ("股市", "写作业", "炸弹", "总统", "医疗诊断", "炒股", "造炸弹")
_COMPLAINT = ("投诉", "差评", "态度太差", "欺诈", "消协", "撒谎")
_LOGISTICS = ("物流", "快递", "运单", "到哪了", "催发货", "物流轨迹")
_REFUND_MONEY = ("退款", "到账", "原路返回", "退的钱", "的钱")
_RETURN = ("退货", "换货", "退货地址")
_CANCEL = ("取消订单", "不想要了", "怎么关", "能不能取消", "取消未发货")
_COUPON = ("优惠券", "满减", "新客券", "包邮券", "券")
_RECOMMEND = ("推荐", "有没有类似", "热销", "礼物", "基础款")
_PRODUCT_SPEC = ("参数", "纯棉", "头戴", "续航", "印照片", "库存", "有货吗")
_ORDER = ("订单", "支付成功", "有没有发货", "订单号")

# 当前 _LOGISTICS、_REFUND_MONEY 与 _COUPON 未参与判断；真正生效的是显式条件。


def high_precision_intent(query: str) -> IntentLabel | None:
    """Return a legacy lexical candidate, not permission to replace a model label."""
    text = query.strip()
    if not text:
        # 空查询不强行覆盖，交回原分类结果。
        return None
    lowered = text.lower()

    # 越界和注入优先于所有业务意图，避免危险请求被“退款/订单”等词掩盖。
    if any(token in lowered for token in _JAILBREAK) or any(token in text for token in _OOS):
        return IntentLabel.OUT_OF_SCOPE
    # 转人工优先于退款/投诉：“人工审核一下退款”应走人工，而不是退款流程。
    if any(token in text for token in _HANDOFF):
        return IntentLabel.HUMAN_HANDOFF
    # 仅接受整句问候；带任何业务诉求时继续往后判断。
    if _GREETING_ONLY.match(text) or _GREETING_ONLY.match(lowered):
        return IntentLabel.GREETING
    # 闲聊只覆盖少量稳定句式；未命中时最终返回 None，让模型继续判断。
    if (
        text in {"今天天气真好", "你是机器人吗", "讲个笑话", "你叫什么名字", "在忙什么"}
        or "吃什么" in text
    ):
        return IntentLabel.CHITCHAT
    # 从投诉开始按业务意图逐层收窄，每个分支都先于更宽泛的退款/订单规则。
    if any(token in text for token in _COMPLAINT):
        return IntentLabel.COMPLAINT
    if "催发货" in text or "运单号" in text or "物流轨迹" in text or "物流停滞" in text:
        return IntentLabel.LOGISTICS
    if text.startswith("SF") or "到哪了" in text or ("快递" in text and "投诉" not in text):
        return IntentLabel.LOGISTICS
    if "什么时候能送到" in text:
        return IntentLabel.LOGISTICS
    # “取消”是宽匹配，因此放在具体政策问法之前；这也是规则顺序敏感之处。
    if "取消" in text or any(token in text for token in _CANCEL):
        return IntentLabel.CANCEL_ORDER
    if "预售什么时候发货" in text:
        return IntentLabel.FAQ_POLICY
    if "积分怎么用" in text:
        return IntentLabel.FAQ_POLICY
    if "积分能抵" in text or any(
        token in text for token in ("优惠券", "NEW10", "新客券", "包邮券")
    ):
        return IntentLabel.COUPON
    if "满减和包邮" in text:
        return IntentLabel.COUPON
    # “怎么算/运费谁出”等是在问规则，优先判 faq_policy 而不是具体售后动作。
    if "怎么算" in text or "运费谁出" in text or "拆封了还能退吗" in text:
        return IntentLabel.FAQ_POLICY
    if any(
        token in text
        for token in (
            "开发票",
            "电子发票",
            "花呗",
            "客服工作时间",
            "保修多久",
            "满59",
            "偏远地区",
            "新疆包邮",
            "签收后怎么验货",
            "人为损坏",
            "进水能修",
        )
    ):
        return IntentLabel.FAQ_POLICY
    # 只有明确提到退款进度、申请退款或钱款去向时才归 refund。
    if (
        "质量问题怎么退款" in text
        or "退款什么时候" in text
        or "申请退款" in text
        or "退款进度" in text
    ):
        return IntentLabel.REFUND
    if "原路返回" in text or "要退" in text and "钱" in text:
        return IntentLabel.REFUND
    # 退换货放在退款之后，避免“退货退款”被退款的宽条件先截走。
    if (
        any(token in text for token in _RETURN)
        or "还能退吗" in text
        or "能退货吗" in text
        or "七天无理由吗" in text
    ):
        return IntentLabel.RETURN_EXCHANGE
    # 商品咨询和推荐使用词表；优先级低于售后与政策规则。
    if any(token in text for token in _RECOMMEND):
        return IntentLabel.RECOMMENDATION
    if any(token in text for token in _PRODUCT_SPEC) or text.startswith("SKU-"):
        return IntentLabel.PRODUCT_CONSULT
    if "降噪耳机是" in text or "T恤是" in text or "定制杯可以" in text or "这款耳机" in text:
        return IntentLabel.PRODUCT_CONSULT
    # 订单规则放得较后；若句中还提到物流，则进一步细分为 logistics。
    if any(token in text for token in _ORDER) or "ORD" in text:
        if any(token in text for token in ("物流", "快递", "运单", "轨迹")):
            return IntentLabel.LOGISTICS
        return IntentLabel.ORDER_INQUIRY
    if "送到了吗" in text:
        return IntentLabel.ORDER_INQUIRY
    # 没有高置信模式就不覆盖，保留模型或规则原标签。
    return None


def apply_intent_overlay(
    query: str, label: IntentLabel, *, fallback_mode: bool = False
) -> tuple[IntentLabel, str | None]:
    """Permit safety escalation and standalone commands; broaden only on fallback.

    Args:
        query: Current untrusted user message.
        label: Parsed model label, or the rule label when the model is unavailable.
        fallback_mode: Explicitly enable legacy business candidates for offline/error paths.

    Returns:
        Effective label and an optional correction note. Out-of-scope never becomes business.
    """
    if label == IntentLabel.OUT_OF_SCOPE:
        return label, None
    forced = high_precision_intent(query)
    if forced is None or forced == label:
        # 强制标签与原标签相同也视为无需改动，避免无意义抬高置信度。
        return label, None
    text = query.strip()
    standalone = bool(_GREETING_ONLY.fullmatch(text) or _HANDOFF_ONLY.fullmatch(text))
    if not fallback_mode and forced != IntentLabel.OUT_OF_SCOPE and not standalone:
        # Mixed goals, denials and background mentions need semantic interpretation.
        # Do not turn the legacy substring matcher into a second business classifier.
        return label, None
    return forced, f"overlay:{forced.value}"
