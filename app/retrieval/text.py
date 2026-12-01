"""Keep indexed context separate from the original, citable passage."""

from app.schemas.retrieval import RetrievedChunk


def context_header(chunk: RetrievedChunk) -> str:
    """Render document/section identity and explicitly declared applicability.

    Args:
        chunk: Original passage and reviewed source metadata.

    Returns:
        A contextual header without treating unknown applicability as a fact.
    """
    parts = [f"文档：{chunk.title}"]
    if chunk.section and chunk.section != chunk.title:
        parts.append(f"章节：{chunk.section}")
    for key, label in (
        ("product_model", "型号"),
        ("device_os", "适用系统"),
        ("connection_type", "连接方式"),
        ("symptom", "故障范围"),
        ("issuer", "来源类别"),
    ):
        value = chunk.metadata.get(key)
        if value and value != "*":
            parts.append(f"{label}：{value}")
    return "\n".join(parts)


def retrieval_text(chunk: RetrievedChunk) -> str:
    """Use the same optional contextual header in lexical, dense and rerank inputs.

    Args:
        chunk: Passage whose metadata may carry an indexing header.

    Returns:
        Header plus body, or the original body when contextual indexing is disabled.
    """
    header = chunk.metadata.get("retrieval_context")
    return f"{header}\n\n{chunk.content}" if header else chunk.content
