"""Pairwise conflict classifications and decisions across multiple targets."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, UTC
from enum import StrEnum
from math import isclose
from uuid import UUID, uuid4

from .models import Entity


class ConflictType(StrEnum):
    NUMERICAL = "numerical"
    SEMANTIC = "semantic"
    LOGICAL = "logical"
    NONE = "none"
    UNCERTAIN = "uncertain"


class Resolution(StrEnum):
    UPDATE = "update"
    REJECT = "reject"
    REVIEW = "review"


@dataclass(frozen=True)
class ConflictRecord:
    id: UUID = field(default_factory=uuid4, init=False)
    incoming: Entity
    existing: Entity
    conflict_type: ConflictType
    resolution: Resolution
    detected_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class ReviewDecision:
    record_id: UUID
    resolution: Resolution
    resolved_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self):
        if self.resolution is Resolution.REVIEW:
            raise ValueError(
                "Review Decisions only accept UPDATE and REJECT resolutions."
            )


ConflictAssessor = Callable[[Entity, Entity], ConflictType]


def resolve_conflict(
    incoming: Entity, existing: Entity, c_type: ConflictType
) -> Resolution:
    """Send uncertain contradictions and confidence ties for review."""
    if c_type is ConflictType.UNCERTAIN or isclose(
        incoming.confidence, existing.confidence
    ):
        return Resolution.REVIEW
    if incoming.confidence < existing.confidence:
        return Resolution.REJECT
    return Resolution.UPDATE


def reconcile_resolutions(
    assessments: dict[UUID, Resolution],
) -> tuple[Resolution, UUID | None]:
    """Only a single match identifies a target. Multiple matches require review
    unless every comparison rejects the incoming entity.
    """
    if not assessments:
        return Resolution.UPDATE, None

    if len(assessments) == 1:
        key, resolution = next(iter(assessments.items()))
        return resolution, key

    if set(assessments.values()) == {Resolution.REJECT}:
        return Resolution.REJECT, None

    return Resolution.REVIEW, None
