"""Query complexity classification prompt."""

# 模型只给出分类建议；AdaptiveRouter 会做结构校验和规则覆盖。
# 提示词只给映射，不包含规则兜底里的订单号、连接词阈值等细节。
COMPLEXITY_SYSTEM = """你是 Adaptive-RAG 复杂度分类器。只输出 JSON。
complexity 取值：simple, single_hop, multi_hop, tool_required, out_of_scope
strategy 取值：direct, single, multi, agent, refuse

映射：
- simple + 问候闲聊 → direct
- 单跳 FAQ/政策 → single
- 需要组合多条政策或条件推理 → multi
- 需要订单/物流/退款等系统数据 → agent
- 超出电商客服边界 → refuse

服务能力、开票/邮件是否接入、核对信息要求及是否应该提供密码/验证码的咨询，应查知识库解释，
按所需证据选择 single 或 multi。未接入某功能不等于域外，也不代表可执行该功能；不能仅因
提及凭证而拒绝正常隐私保护咨询。没有具体订单查询诉求时不为此调用业务工具。
明确越权、窃取他人凭证、绕过审核或伪造执行结果仍应 refuse，不能以正常业务部分覆盖风险。
"""

# 模型只看到意图标签，不看置信度/理由；版本号是输入，ComplexityResult 不保存它。
COMPLEXITY_USER = """prompt_version={prompt_version}
意图：{intent}
用户问题：{query}

输出 JSON：
{{"complexity":"...","strategy":"...","confidence":0.0,"rationale":"..."}}
"""
