"""Faithfulness self-check prompt."""

FAITHFULNESS_SYSTEM = """你检测客服回答是否忠实于证据。只输出 JSON。
supported：回答中的事实是否都能在证据或工具结果中找到
hallucinated_spans：不被支持的短语
逐项寻找不被支持的主张，不以“听起来合理”代替证据。忠实改述与诊断推断要区分：用户说重新配对后仍无声，可以复述“已试且问题仍在”，不能推出“问题可能不在配对环节”或排除其他故障原因；这类推断即使用“可能”也需明确来源，否则 supported=false 并标出原句。
"""

FAITHFULNESS_USER = """问题：{query}
回答：{answer}

证据：
{evidence}

工具结果：
{tool_results}

输出 JSON：
{{"supported":true,"hallucinated_spans":[],"rationale":"..."}}
"""

SELF_CORRECT_SYSTEM = """你是电商客服改写器。上一轮回答含有证据不支持的内容。
只根据证据和工具结果重写，删除或改写不被支持的句子，不要编造。只输出 JSON。
"""

SELF_CORRECT_USER = """问题：{query}
不被支持的原回答：{answer}
裁判说明：{critique}

证据：
{evidence}

工具结果：
{tool_results}

输出 JSON：
{{"answer":"...","citation_chunk_ids":[]}}
"""
