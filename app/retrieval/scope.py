"""Apply the same task constraints before lexical and dense top-k selection."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass

from app.schemas.retrieval import RetrievedChunk
from app.schemas.task import TroubleshootingTask


def tags(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()] or ["*"]


@dataclass(frozen=True)
class RetrievalScope:
    product_model: str
    device_os: str | None = None
    connection_type: str | None = None
    symptom: str | None = None
    excluded_steps: tuple[str, ...] = ()
    document_types: tuple[str, ...] = ("troubleshooting_step",)

    @classmethod
    def for_task(cls, task: TroubleshootingTask) -> "RetrievalScope":
        return cls(
            task.product_model or "",
            task.device_os,
            task.connection_type,
            task.symptom,
            tuple(sorted(step.code for step in task.attempted_steps)),
        )

    @classmethod
    def for_query(cls, query: str) -> "RetrievalScope":
        """Constrain explicit facts for the single-model store, without inventing a task.

        Multiple device/connection mentions indicate a comparison: keep that
        dimension open. An unsupported model never inherits the store's default.
        """
        models = set()
        for match in re.finditer(
            r"(?<![A-Za-z0-9])W[HF][-\s]?[A-Z]{0,3}\d{3,4}[A-Z0-9]{0,8}(?![A-Za-z0-9])", query, re.I
        ):
            compact = re.sub(r"[-\s]", "", match.group()).upper()
            models.add(compact[:2] + "-" + compact[2:])
        if re.search(r"AirPods|JBL\s*Tune", query, re.I):
            models.add("unsupported_model")
        product = (
            next(iter(models))
            if len(models) == 1
            else "__multiple_models__"
            if models
            else "WH-CH720N"
        )
        systems = set()
        for pattern, name in (
            (r"iPhone|iOS|苹果手机", "iOS"),
            (r"Android|安卓", "Android"),
            (r"(?<![A-Za-z])Mac(?:OS)?(?![A-Za-z])", "macOS"),
            (r"(?:Windows|Win)\s*11", "Windows 11"),
            (r"(?:Windows|Win)\s*10", "Windows 10"),
        ):
            if re.search(pattern, query, re.I):
                systems.add(name)
        connections = set()
        if re.search(r"蓝牙|Bluetooth", query, re.I):
            connections.add("bluetooth")
        if re.search(r"有线|耳机线|音频线|3\.5\s*mm", query, re.I):
            connections.add("wired")
        return cls(
            product,
            next(iter(systems)) if len(systems) == 1 else None,
            next(iter(connections)) if len(connections) == 1 else None,
            document_types=(
                "troubleshooting_step",
                "reference",
                "product_guide",
                "store_policy",
                "service_reference",
            ),
        )

    def accepts(self, chunk: RetrievedChunk) -> bool:
        """Apply the same reviewed-model/type/applicability constraints in every backend."""
        meta = chunk.metadata
        if (
            meta.get("product_model") != self.product_model
            or meta.get("review_status") != "verified"
            or meta.get("document_type") not in self.document_types
        ):
            return False
        if meta.get("step_code") in self.excluded_steps:
            return False
        for field in ("device_os", "connection_type", "symptom"):
            expected = getattr(self, field)
            allowed = tags(meta.get(field, "*"))
            if expected and expected not in allowed and "*" not in allowed:
                return False
        return True

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:24]

    def qdrant_filter(self):
        """Build server-side constraints so unrelated hits cannot fill the candidate window."""
        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        must = [
            FieldCondition(key=f"metadata.{key}", match=MatchValue(value=value))
            for key, value in {
                "product_model": self.product_model,
                "review_status": "verified",
            }.items()
        ]
        must.append(
            FieldCondition(
                key="metadata.document_type", match=MatchAny(any=list(self.document_types))
            )
        )
        for field in ("device_os", "connection_type", "symptom"):
            expected = getattr(self, field)
            if expected:
                must.append(
                    FieldCondition(
                        key=f"applicability.{field}", match=MatchAny(any=[expected, "*"])
                    )
                )
        excluded = (
            [
                FieldCondition(
                    key="metadata.step_code", match=MatchAny(any=list(self.excluded_steps))
                )
            ]
            if self.excluded_steps
            else []
        )
        return Filter(must=must, must_not=excluded)
