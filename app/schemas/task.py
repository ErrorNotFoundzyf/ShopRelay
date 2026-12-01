"""Optional, user-reported troubleshooting state; never an execution credential."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.ids import new_id

StepCode = Literal[
    "re_pair",
    "select_audio_output",
    "adjust_volume",
    "restart_device",
    "restart_headset",
    "reset_headset",
    "initialize_headset",
    "check_cable",
    "select_call_device",
    "reduce_interference",
    "prioritize_connection",
]
Symptom = Literal["no_audio", "microphone", "pairing", "intermittent_audio"]
TaskSlot = Literal["product_model", "device_os", "connection_type", "symptom"]


class TaskPhase(str, Enum):
    COLLECTING = "collecting_information"
    DIAGNOSING = "diagnosing"
    RESOLVED = "resolved"
    CANCELLED = "cancelled"


class TaskEvidence(BaseModel):
    """Exact user wording supporting a field, not independently verified product data."""

    model_config = ConfigDict(extra="forbid")
    quote: str = Field(min_length=1, max_length=240)
    kind: Literal["user_report"] = "user_report"
    source_message_id: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )


class TaskConstraint(TaskEvidence):
    device_scope: str = ""


class AttemptedStep(BaseModel):
    """A step the user reports performing, rather than a suggested next action."""

    model_config = ConfigDict(extra="forbid")
    code: StepCode
    evidence: TaskEvidence


class TroubleshootingTask(BaseModel):
    """First version maintains at most one current task per owned conversation."""

    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(default_factory=lambda: new_id("task_"), max_length=64)
    product_model: str | None = Field(default=None, max_length=64)
    device_os: Literal["Windows", "Windows 10", "Windows 11", "macOS", "Android", "iOS"] | None = (
        None
    )
    connection_type: Literal["bluetooth", "wired"] | None = None
    symptom: Symptom | None = None
    attempted_steps: list[AttemptedStep] = Field(default_factory=list, max_length=11)
    evidence: dict[str, TaskEvidence] = Field(default_factory=dict)
    device_scope: str = Field(default="", exclude_if=lambda value: not value)
    constraints: list[TaskConstraint] = Field(
        default_factory=list, exclude_if=lambda items: not items
    )
    awaiting_field: TaskSlot | None = None
    phase: TaskPhase = TaskPhase.COLLECTING

    def applicable_constraints(self) -> list[TaskConstraint]:
        """Return restrictions reported for the current device environment."""
        return [
            item
            for item in self.constraints
            if not item.device_scope or item.device_scope == self.device_scope
        ]

    @property
    def active(self) -> bool:
        """Whether the task can accept continuation or slot completion."""
        return self.phase in {TaskPhase.COLLECTING, TaskPhase.DIAGNOSING}
