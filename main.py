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

class Resolution(StrEnum):
    UPDATE = "update"
    REJECT = "reject"
    REVIEW = "review"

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
    norm_product = (sum(a_i**2 for a_i in a) ** 0.5) * (sum(b_i**2 for b_i in b) ** 0.5)
    if norm_product == 0.0:
        raise ValueError("Medians of size 0 detected")
    return sum(a_i * b_i for a_i, b_i in zip(a,b, strict=True)) / norm_product

class MemoryGraph:
    def __init__(self, similarity_threshold: float = 0.4):
        self._nodes: dict[UUID, Entity] = {}
        self._edges: dict[tuple[UUID, UUID, EdgeType], Edge] = {}
        self._hyperedges: dict[UUID, HyperEdge] = {}
        self._messages_by_entity: dict[UUID, set[UUID]] = {}
        self._associations: dict[UUID, dict[UUID, Edge]] = {}
        self._incoming: dict[UUID, set[Edge]] = {}
        self._outgoing: dict[UUID, set[Edge]] = {}
        self._dirty: set[UUID] = set()
        self. similarity_threshold = similarity_threshold
        self._history: dict[UUID, list[Entity]] = {}

    def add_entity(self, entity: Entity) -> None:
        if entity.id in self._nodes:
            raise ValueError("Entity already exists in graph.")
        proposed_edges = self._calculate_associations(entity)
        self._messages_by_entity[entity.id] = set()
        self._incoming[entity.id] = set()
        self._outgoing[entity.id] = set()
        self._associations[entity.id] = {}
        self._nodes[entity.id] = entity
        self._associate(proposed_edges)
        # add_edge already marks any neighbors linked to this new entity.
        self._dirty.add(entity.id)

    def update_entity(
        self,
        entity_id: UUID,
        incoming: Entity
    ) -> None:
        outgoing = self.get_entity(entity_id)
        if outgoing is None:
            raise ValueError("entity_id doesn't exist")
        new_entity = replace(incoming,id=outgoing.id, updated_at=datetime.now(UTC))
        proposed_edges = self._calculate_associations(new_entity)
        old_frontier = self.update_frontier({entity_id})
        self._history.setdefault(entity_id, []).append(outgoing)
        affected_associations = self.associations(outgoing.id)
        for edge in affected_associations:
            source, target = sorted((edge.source, edge.target))
            self._edges.pop((source, target, edge.edge_type))
            self._associations[edge.source].pop(edge.target)
            self._associations[edge.target].pop(edge.source)
        self._nodes[new_entity.id] = new_entity
        self._associate(proposed_edges)
        new_frontier = self.update_frontier({entity_id})
        self._dirty.update(old_frontier | new_frontier)

    def link_message(self, message: Observation) -> HyperEdge | None:
        """Call after adding all entities extracted from this message."""
        members = frozenset(
            entity.id for entity in self._nodes.values() if entity.context_id == message.id
        )
        if len(members) < 2:
            return None
        hyperedge = HyperEdge(message.id, message.content, members)
        self.add_hyperedge(hyperedge)
        return hyperedge

    def add_hyperedge(self, hyperedge: HyperEdge) -> None:
        """Record one complete message and its unweighted directed star."""
        previous = self._hyperedges.get(hyperedge.message_id)
        if previous is not None:
            if previous == hyperedge:
                return
            raise ValueError("Message ID already linked to different content or entities.")

        # All arcs leave the same hub. A cycle must already have a path from
        # a leaf back to that hub, so we can validate the entire star up front.
        edges = hyperedge.star_edges()
        for edge in edges:
            self._validate_edge(edge)
        for edge in edges:
            self._store_edge(edge)

        self._hyperedges[hyperedge.message_id] = hyperedge
        for member in hyperedge.connections:
            self._messages_by_entity[member].add(hyperedge.message_id)
        # Every participant, including the hub, has new retrieval context.
        self._dirty.update(hyperedge.connections)

    def get_hyperedge(self, message_id: UUID) -> HyperEdge:
        return self._hyperedges[message_id]

    def cooccurrence_neighbors(self, entity_id: UUID) -> set[UUID]:
        """Return direct co-mentions across messages, independent of star direction."""
        neighbors: set[UUID] = set()
        for message_id in self._messages_by_entity[entity_id]:
            neighbors.update(self._hyperedges[message_id].connections)
        neighbors.discard(entity_id)
        return neighbors

    def add_edge(self, edge: Edge) -> None:
        self._validate_edge(edge)
        self._store_edge(edge)

    def _validate_edge(self, edge: Edge) -> None:
        if edge.source not in self._nodes:
            raise ValueError("Edge source not in graph.")
        if edge.target not in self._nodes:
            raise ValueError("Edge target not in graph.")
        if (
            edge.edge_type == EdgeType.PREREQUISITE
            and edge not in self._outgoing[edge.source]
            and self._would_create_cycle(edge.source, edge.target)
        ):
            raise ValueError("Adding this edge would create a cycle.")

    def _store_edge(self, edge: Edge) -> None:
        # Only the nodes whose own neighborhoods changed need rescoring.
        if edge.edge_type == EdgeType.ASSOCIATION:
            previous = self._associations[edge.source].get(edge.target)
            if previous is not None and previous.weight == edge.weight:
                return
            source, target = sorted((edge.source, edge.target))
            self._associations[source][target] = edge
            self._associations[target][source] = edge
            affected = (source, target)
        else:
            if edge in self._outgoing[edge.source]:
                return
            source, target = edge.source, edge.target
            self._incoming[target].add(edge)
            self._outgoing[source].add(edge)
            affected = (target,)

        self._edges[source, target, edge.edge_type] = edge
        self._dirty.update(affected)

    def _would_create_cycle(self, source: UUID, target: UUID) -> bool:
        stack = [target]
        visited = set()

        while stack:
            current = stack.pop()
            if current == source:
                return True
            if current in visited:
                continue
            visited.add(current)
            for e in self.outgoing(current):
                stack.append(e.target)
        return False

    def incoming(self, entity_id: UUID) -> set[Edge]:
        return self._incoming[entity_id].copy()

    def outgoing(self, entity_id: UUID) -> set[Edge]:
        return self._outgoing[entity_id].copy()

    def get_entity(self, entity_id: UUID) -> Entity:
        return self._nodes[entity_id]

    def _calculate_associations(self, entity: Entity) -> list[Edge]:
        if entity.embedding is None:
            raise ValueError("Embedding required for calculating associations.")

        proposed_edges = []

        for n_i in self._nodes.values():
            if n_i.id == entity.id or n_i.embedding is None:
                continue
            c_s = cosine_similarity(entity.embedding,n_i.embedding)
            if c_s >= self.similarity_threshold:
                proposed_edges.append(Edge(entity.id, n_i.id, EdgeType.ASSOCIATION, c_s))

        return proposed_edges

    def _associate(self, edges: list[Edge]) -> None:
        for e in edges:
            self.add_edge(e)

    def associations(self, entity_id: UUID) -> set[Edge]:
        return set(self._associations[entity_id].values())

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

    def resolve_conflict(
        self,
        incoming: Entity,
        existing: Entity,
    ) -> Resolution:
        if isclose(incoming.confidence, existing.confidence):
            return Resolution.REVIEW
        elif incoming.confidence < existing.confidence:
            return Resolution.REJECT
        else:
            return Resolution.UPDATE

    def assess_ingestion(
        self,
        entity: Entity,
        assessor: Callable[[Entity, Entity], bool],
        k: int = 5,
    ) -> dict[UUID, Resolution]:
        conflicts = self.detect_conflicts(entity,assessor,k)
        assessments: dict[UUID, Resolution] = {}
        for conflict in conflicts:
            assessments[conflict.id] = self.resolve_conflict(entity, conflict)
        return assessments

    def reconcile_resolutions(
        self,
        assessments: dict[UUID, Resolution]
    ) -> Resolution:
        outcomes = set(assessments.values())

        if not outcomes or outcomes == {Resolution.UPDATE}:
            return Resolution.UPDATE

        if outcomes == {Resolution.REJECT}:
            return Resolution.REJECT

        return Resolution.REVIEW

    def history(self, entity_id: UUID) -> tuple[Entity, ...]:
        return tuple(self._history.get(entity_id, ()))

    def ingest(
        self,
        entity: Entity,
        assessor: Callable[[Entity, Entity], bool],
        k: int = 5,
    ) -> Resolution:
        assessments = self.assess_ingestion(entity=entity, assessor=assessor, k=k)
        resolution = self.reconcile_resolutions(assessments=assessments)
        if resolution is Resolution.REJECT:
            return Resolution.REJECT
        if resolution is Resolution.REVIEW:
            return Resolution.REVIEW
        if entity.id in self._nodes:
            self.update_entity(entity_id=entity.id,incoming=entity)
        else:
            self.add_entity(entity=entity)
        return Resolution.UPDATE
