"""Load explicit, hash-checked document manifests without scanning unrelated files."""

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator, model_validator

from app.core.enums import DocumentCategory


class CorpusSource(BaseModel):
    id: str
    title: str
    url: HttpUrl | None = None
    section: str
    checked_on: str
    issuer: Literal["official", "simulated_store", "project"] | None = None
    file: str | None = None
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @field_validator("url")
    @classmethod
    def require_https(cls, value: HttpUrl | None) -> HttpUrl | None:
        if value is not None and value.scheme != "https":
            raise ValueError("corpus sources must use HTTPS")
        return value

    @model_validator(mode="after")
    def valid_reference(self) -> "CorpusSource":
        if (self.url is None) == (self.file is None):
            raise ValueError("source requires exactly one HTTPS URL or local provenance file")
        if self.file is not None and (
            not self.sha256 or self.issuer not in {"simulated_store", "project"}
        ):
            raise ValueError("local sources require an issuer and provenance checksum")
        if self.url is not None and self.issuer in {"simulated_store", "project"}:
            raise ValueError("project policies use local provenance, not invented official URLs")
        return self


class CorpusDocument(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    file: str
    title: str
    source_id: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    product_model: str
    document_type: Literal[
        "troubleshooting_step", "reference", "product_guide", "store_policy", "service_reference"
    ]
    category: DocumentCategory | None = None
    review_status: Literal["verified"]
    device_os: list[str] = Field(default_factory=lambda: ["*"])
    connection_type: list[str] = Field(default_factory=lambda: ["*"])
    symptom: list[str] = Field(default_factory=lambda: ["*"])
    step_code: str = ""


class CorpusManifest(BaseModel):
    schema_version: Literal[1, 2]
    corpus_id: str
    version: str
    content_kind: Literal["project_fact_summary", "mixed_product_and_store"]
    sources: list[CorpusSource]
    documents: list[CorpusDocument] = Field(min_length=1, max_length=256)

    @property
    def fingerprint(self) -> str:
        # New optional fields are absent from v1 serialization, preserving pinned fingerprints.
        encoded = json.dumps(
            self.model_dump(mode="json", exclude_none=True), sort_keys=True, ensure_ascii=False
        )
        return hashlib.sha256(encoded.encode()).hexdigest()

    def checked_files(self, root: Path) -> list[tuple[Path, CorpusDocument, CorpusSource]]:
        """Validate all paths, references and hashes before parsing or embedding anything."""
        root = root.resolve()
        sources = {source.id: source for source in self.sources}
        if len(sources) != len(self.sources) or len({d.id for d in self.documents}) != len(
            self.documents
        ):
            raise ValueError("duplicate corpus source or document ID")
        if len({d.file for d in self.documents}) != len(self.documents):
            raise ValueError("duplicate corpus file")
        for source in self.sources:
            if self.schema_version == 2 and source.issuer is None:
                raise ValueError("v2 sources must declare their issuer")
            if source.file is not None:
                source_path = (root / source.file).resolve()
                if not source_path.is_relative_to(root) or source_path.suffix.lower() != ".md":
                    raise ValueError("provenance file must be Markdown within corpus root")
                normalized = source_path.read_text(encoding="utf-8")
                if hashlib.sha256(normalized.encode()).hexdigest() != source.sha256:
                    raise ValueError("provenance checksum mismatch")
        checked = []
        for document in self.documents:
            path = (root / document.file).resolve()
            if not path.is_relative_to(root) or path.suffix.lower() != ".md":
                raise ValueError("corpus document must be a Markdown file within its root")
            if document.source_id not in sources:
                raise ValueError("unknown corpus source")
            source = sources[document.source_id]
            if self.schema_version == 2:
                if document.category is None:
                    raise ValueError("v2 documents must declare their category")
                if (source.issuer == "simulated_store") != (
                    document.document_type == "store_policy"
                ):
                    raise ValueError("store policies must use simulated-store provenance")
            normalized = path.read_text(encoding="utf-8").replace("\r\n", "\n")
            if hashlib.sha256(normalized.encode()).hexdigest() != document.sha256:
                raise ValueError("corpus document checksum mismatch")
            if document.document_type == "troubleshooting_step" and not document.step_code:
                raise ValueError("diagnostic steps must declare their step code")
            checked.append((path, document, source))
        return checked

    def metadata(self, document: CorpusDocument, source: CorpusSource) -> dict[str, str]:
        """Metadata survives chunking and both retrieval backends."""
        metadata = {
            "corpus_id": self.corpus_id,
            "corpus_version": self.version,
            "corpus_fingerprint": self.fingerprint,
            "product_model": document.product_model,
            "document_type": document.document_type,
            "review_status": document.review_status,
            "step_code": document.step_code,
            "source_title": source.title,
            "source_section": source.section,
            "source_id": source.id,
            "checked_on": source.checked_on,
            "device_os": ",".join(document.device_os),
            "connection_type": ",".join(document.connection_type),
            "symptom": ",".join(document.symptom),
        }
        if source.url is not None:
            metadata["source_url"] = str(source.url)
        if source.file is not None:
            metadata["source_file"] = source.file
        metadata["issuer"] = source.issuer or "official"
        return metadata


def load_manifest(root: Path) -> CorpusManifest | None:
    """A missing manifest denotes a legacy corpus; an invalid manifest never falls back."""
    path = root / "manifest.json"
    return (
        CorpusManifest.model_validate_json(path.read_text(encoding="utf-8"))
        if path.exists()
        else None
    )
