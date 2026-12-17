"""Immutable entities, observations, and graph links."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID, uuid4


class MemoryType(StrEnum):
    EVENT = "event"
    PERSONA = "persona"
    RELATIONSHIP = "relationship"


class EdgeType(StrEnum):
    PREREQUISITE = "prerequisite"
    ASSOCIATION = "association"


@dataclass(frozen=True)
class Edge:
    source: UUID
    target: UUID
    edge_type: EdgeType
    weight: float | None = None

    def __post_init__(self):
        if self.edge_type == EdgeType.ASSOCIATION and self.weight is None:
            raise ValueError("Association edges require weights.")

        if self.edge_type == EdgeType.PREREQUISITE and self.weight is not None:
            raise ValueError("PREREQUISITE edges are weightless.")

        if self.source == self.target:
            raise ValueError("Source and Target UUID's must be different.")


@dataclass(frozen=True)
class HyperEdge:
    """All entities mentioned together in one source message."""

    message_id: UUID
    content: str
    connections: frozenset[UUID]

    def __post_init__(self) -> None:
        members = frozenset(self.connections)
        if len(members) < 2:
            raise ValueError("A hyperedge requires at least two distinct entities.")
        object.__setattr__(self, "connections", members)

    def star_edges(self) -> tuple[Edge, ...]:
        """Project the message onto the prerequisite graph in lexical ID order."""
        hub, *leaves = sorted(self.connections, key=str)
        return tuple(Edge(hub, leaf, EdgeType.PREREQUISITE) for leaf in leaves)


@dataclass(frozen=True)
class Observation:
    id: UUID = field(default_factory=uuid4, init=False)
    content: str
    source: str
    # TODO: Look into slots
    received_at: datetime = field(default_factory=lambda: datetime.now(UTC), init=False)


@dataclass(frozen=True)
class Entity:
    content: str
    memory_type: MemoryType
    confidence: float
    embedding: tuple[float, ...]
    context_id: UUID | None = None
    id: UUID = field(default_factory=uuid4)
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self):
        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")
        if not self.embedding or not any(self.embedding):
            raise ValueError("A nonzero embedding is required.")
