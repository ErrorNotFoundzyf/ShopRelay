"""Typed data shared by memory routing, persistence and prompt assembly."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

PreferenceField = Literal["wear_style", "noise_cancellation"]
EpisodeKind = Literal["troubleshooting", "support", "products"]


class PreferenceChange(BaseModel):
    field: PreferenceField
    value: str | None


class DeviceReport(BaseModel):
    model: str = Field(min_length=1, max_length=64)
    relation: Literal["in_use", "purchased"]
    active: bool = True


class PresentedProduct(BaseModel):
    sku: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=128)


class MemoryEpisode(BaseModel):
    source_message_id: int | None = None
    episode_id: str
    kind: EpisodeKind
    object_id: str
    occurred_at: datetime
    text: str
    order_id: str | None = None
    group_id: str | None = None
    event_type: str | None = None
    step_code: str | None = None
    device_os: str | None = None
    connection_type: str | None = None
    symptom: str | None = None
    products: list[PresentedProduct] = Field(default_factory=list)
