"""Retrieved chunk and citation schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.enums import DocumentCategory
from app.core.error_codes import ErrorCode


class RetrievedChunk(BaseModel):  # 文本切分后的较短的文本块
    # chunk_id 是跨建库轮次保持稳定的业务标识；document_id 标识来源文件。
    chunk_id: str
    document_id: str
    title: str  # 来自的文档的标题内容
    content: str  # 这个块的正文内容
    score: float  # 检索分数
    rank: int | None = None
    source: str = "hybrid"
    category: DocumentCategory = DocumentCategory.FAQ
    section: str | None = None
    chunk_index: int = 0
    policy_version: str = "v1"
    # metadata 保存解析器、元素类型、页码等追溯信息；不同解析路径字段可能不同。
    metadata: dict[str, str] = Field(default_factory=dict)


class EvidenceAspect(BaseModel):
    """One actually asked matter and its evidence; contains no generated product facts."""

    model_config = ConfigDict(extra="forbid")
    question_span: str = Field(min_length=2, max_length=160)
    status: Literal["supported", "missing", "conflicting"]
    chunk_ids: list[str] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def check_evidence_ids(self) -> "EvidenceAspect":
        """Require evidence for supported matters; related text does not fill a gap."""
        if self.status == "supported" and not self.chunk_ids:
            raise ValueError("supported aspect needs evidence")
        if self.status == "missing" and self.chunk_ids:
            raise ValueError("missing aspect cannot claim supporting evidence")
        if len(self.chunk_ids) != len(set(self.chunk_ids)):
            raise ValueError("duplicate aspect evidence")
        return self


class EvidenceAssessment(BaseModel):
    """Evidence sufficiency is distinct from relevance and provider availability."""

    status: Literal[
        "sufficient",
        "partial",
        "insufficient",
        "irrelevant",
        "conflicting",
        "unavailable",
        "unassessed",
    ]
    aspects: list[EvidenceAspect] = Field(default_factory=list, max_length=6)
    missing_aspect: str = ""
    rationale: str = ""
    # Backend diagnostics only; never copy provider exception text or model output.
    error_code: ErrorCode | None = None
    grade_attempts: int = Field(default=1, exclude=True)

    @model_validator(mode="after")
    def check_answer_scope(self) -> "EvidenceAssessment":
        """Partial generation needs both a supported scope and an explicit unresolved scope."""
        statuses = {aspect.status for aspect in self.aspects}
        if self.status == "partial" and statuses != {"supported", "missing"}:
            raise ValueError("partial assessment needs supported and missing aspects")
        if self.status == "sufficient" and statuses - {"supported"}:
            raise ValueError("sufficient assessment cannot contain unresolved aspects")
        return self


class Citation(BaseModel):
    # 引用只携带展示和回查所需的最少字段，chunk_id 用于定位具体切片。
    # 不复制正文和 score，避免响应膨胀，也避免把引用误当成证据本身。
    document_id: str
    title: str
    chunk_id: str
    section: str | None = None
    source_url: str | None = None
    corpus_version: str | None = None

    @classmethod
    def from_chunk(cls, chunk: RetrievedChunk) -> "Citation":
        """Return source provenance from an actual retrieved chunk, not model text."""
        return cls(
            document_id=chunk.document_id,
            title=chunk.title,
            chunk_id=chunk.chunk_id,
            section=chunk.metadata.get("source_section") or chunk.section,
            source_url=chunk.metadata.get("source_url"),
            corpus_version=chunk.metadata.get("corpus_version"),
        )


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    category: DocumentCategory | None = None
