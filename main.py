from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from math import fsum, isclose, log2
from types import MappingProxyType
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
        if self.edge_type == EdgeType.ASSOCIATION and self.weight == None:
            raise ValueError("Association edges require weights.")
        if self.source == self.target:
            raise ValueError("Source and Target UUID's must be different.")

@dataclass(frozen=True)
class Observation:
    id: UUID = field(default_factory=uuid4, init=False)
    content: str
    source: str
    # TODO: Look into slots
    received_at: datetime = field(default_factory=lambda: datetime.now(UTC), init=False)

class Relation(StrEnum):
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    SUPERSEDES = "supersedes"
    CORRECTS = "corrects"

@dataclass(frozen=True)
class Reference:
    target_id: UUID
    relation: Relation

# a claim can exist without ever becoming a belief
@dataclass(frozen=True)
class Claim:
    id: UUID = field(default_factory=uuid4, init=False)
    subject: str
    predicate: str
    object: str
    confidence: float
    valid_from: datetime | None 
    observation_id: UUID
    references: tuple[Reference, ...] = ()
    
    def __post_init__(self):
        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")

    def is_confirmed(
        self,
        belief: "Belief",
        max_entropy: float,
        min_confidence: float = 0.6
    ) -> bool:
        return self.confidence >= min_confidence and belief.entropy() <= max_entropy
@dataclass(frozen=True)
class Belief:
    subject: str
    predicate: str
    distribution: dict[str, float]
    id: UUID = field(default_factory=uuid4)
    evidence : tuple[UUID, ...] = ()
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self):
        if not all (0 <= p <= 1 for p in self.distribution.values()):
            raise ValueError("Invalid probability")
        if not isclose(fsum(self.distribution.values()), 1.0):
            raise ValueError("New probabilities must sum to 1")
        object.__setattr__(
            self,
            "distribution",
            MappingProxyType(dict(self.distribution))
        )
    def update(
        self,
        likelihood: dict[str, float],
        claim: UUID
    ) -> "Belief":
        if claim in self.evidence:
            return self
        new_distribution = bayesian_update(self.distribution, likelihood)
        return replace(self, distribution=new_distribution, evidence=self.evidence + (claim,), updated_at=datetime.now(UTC))
    
    def most_likely(self) -> tuple[str, ...]:
        max_p = max(self.distribution.values())
        result = ()
        for key, p in self.distribution.items():
            if isclose(p, max_p):
                result = result + (key,)
        return result

    def entropy(self) -> float:
        return -fsum([p_n * log2(p_n) for p_n in self.distribution.values() if p_n > 0])

@dataclass(frozen=True)
class Entity:
    id: UUID = field(default_factory=uuid4, init=False)
    content: str
    memory_type: MemoryType
    confidence: float
    embedding: tuple[float, ...] | None = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self):
        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")             

def bayesian_update(
    prior: dict[str, float],
    likelihood: dict[str, float],
) -> dict[str, float]:
    """Update a discrete prior using one conditional probability per state."""
    if not prior or prior.keys() != likelihood.keys():
        raise ValueError("Prior and likelihood must have the same nonempty set of states")

    weights: dict[str, float] = {}
    for key, probability in prior.items():
        if not 0 <= probability <= 1:
            raise ValueError(f"Prior for {key!r} must be between 0 and 1")
        if not 0 <= likelihood[key] <= 1:
            raise ValueError(f"Likelihood for {key!r} must be between 0 and 1")
        weights[key] = probability * likelihood[key]

    if not isclose(fsum(prior.values()), 1.0):
        raise ValueError("Prior probabilities must sum to 1")

    sum_weights = fsum(weights.values())
    if sum_weights == 0:
        raise ValueError("Evidence has zero probability under the prior")

    for key in weights:
        weights[key] /= sum_weights
    return weights

def cosine_similarity(
    a: tuple[float, ...],
    b: tuple[float, ...]
) -> float:
    return sum(a_i * b_i for a_i, b_i in zip(a,b, strict=True)) / ((sum(a_i**2 for a_i in a) ** 0.5) * (sum(b_i**2 for b_i in b) ** 0.5)) 

class MemoryGraph:
    def __init__(self, similarity_threshold: float = 0.4):
        self._nodes: dict[UUID, Entity] = {}
        self._edges: dict[tuple[UUID, UUID, EdgeType], Edge] = {}
        self._dirty: set[UUID] = set()
        self. similarity_threshold = similarity_threshold
    def add_entity(self, entity: Entity) -> None:
        self._nodes[entity.id] = entity
        self._associate(entity)
    def add_edge(self,edge: Edge) -> None:
        if edge.edge_type == EdgeType.ASSOCIATION:
            source, target = sorted((edge.source, edge.target))
        else:
            source, target = edge.source, edge.target
        key = (source, target, edge.edge_type)
        self._edges[key] = edge
    def incoming(self, entity_id: UUID) -> set[Edge]:
        return {e for e in self._edges.values() if e.edge_type == EdgeType.PREREQUISITE and e.target == entity_id}
    def outgoing(self, entity_id: UUID) -> set[Edge]:
        return {e for e in self._edges.values() if e.edge_type == EdgeType.PREREQUISITE and e.source == entity_id}
    def get_entity(self, entity_id: UUID) -> Entity:
        return self._nodes[entity_id]
    def _associate(self, entity: Entity) -> None:
        if entity.embedding is None:
            return
        for n_i in self._nodes.values():
            if n_i.id == entity.id or n_i.embedding is None:
                continue
            c_s = cosine_similarity(entity.embedding,n_i.embedding)
            if c_s >= self.similarity_threshold:
                self.add_edge(Edge(entity.id, n_i.id, EdgeType.ASSOCIATION, c_s))
    def associations(self, entity_id: UUID) -> set[Edge]:
        return {e for e in self._edges.values() if e.edge_type == EdgeType.ASSOCIATION and (e.source == entity_id or e.target == entity_id)}
    def update_frontier(self, changed: set[UUID]) -> set[UUID]:
        frontier = changed.copy()

        for e in changed:
            frontier.update(e_n.target for e_n in self.outgoing(e))
            for edge in self.associations(e):
                frontier.update((edge.source, edge.target))
        return frontier
    def mark_dirty(self, changed: set[UUID]) -> None:
        self._dirty.update(self.update_frontier(changed))

    def dirty_nodes(self) -> set[UUID]:
        return self._dirty.copy()

    def mark_clean(self, entity_id: UUID) -> None:
        self._dirty.discard(entity_id)

    def nearest_neighbors(
        self,
        embedding: tuple[float, ...],
        k: int = 5,
        exclude_id: UUID | None = None
    ) -> list[tuple[Entity, float]]:
        if k <= 0:
            raise ValueError("k must be positive")
        neighbors:list[tuple[Entity, float]] = []

        for node in self._nodes.values():
            if node.embedding is None or exclude_id == node.id:
                continue
            neighbors.append((node,cosine_similarity(embedding,node.embedding)))
        neighbors.sort(key=lambda pair: pair[1], reverse=True)
        return neighbors[:k]
    def detect_conflicts(
        self,
        entity: Entity,
        assessor: Callable[[Entity, Entity], bool],
        k: int = 5,
    ) -> list[Entity]:
        if entity.embedding is None:
            raise ValueError("Entity doesn't have an embedding.")
        conflicting_neighbors: list[Entity] = []
        neighbors = self.nearest_neighbors(entity.embedding, k, entity.id)
        for candidate , _ in neighbors:
            if assessor(entity, candidate):
                conflicting_neighbors.append(candidate)
        return conflicting_neighbors