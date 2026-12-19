"""Memory graph storage, search, and ingestion."""

from dataclasses import replace
from datetime import UTC, datetime
from uuid import UUID

from . import conflicts
from .conflicts import (
    ConflictAssessor,
    ConflictRecord,
    ConflictType,
    Resolution,
    ReviewDecision,
)
from .models import Edge, EdgeType, Entity, HyperEdge, MemoryType, Observation

_IngestionKey = tuple[UUID, UUID | None, MemoryType, str, float, tuple[float, ...]]


def _ingestion_key(entity: Entity) -> _IngestionKey:
    """A retry can have a new updated_at timestamp but must carry the same payload."""
    return (
        entity.id,
        entity.context_id,
        entity.memory_type,
        entity.content,
        entity.confidence,
        tuple(entity.embedding),
    )


def cosine_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    norm_product = (sum(a_i**2 for a_i in a) ** 0.5) * (sum(b_i**2 for b_i in b) ** 0.5)
    if norm_product == 0.0:
        raise ValueError("Medians of size 0 detected")
    return sum(a_i * b_i for a_i, b_i in zip(a, b, strict=True)) / norm_product


class MemoryGraph:
    """Store active entities, their links, and the history of accepted revisions."""

    def __init__(self, similarity_threshold: float = 0.4):
        self._nodes: dict[UUID, Entity] = {}
        self._edges: dict[tuple[UUID, UUID, EdgeType], Edge] = {}
        self._hyperedges: dict[UUID, HyperEdge] = {}
        self._messages_by_entity: dict[UUID, set[UUID]] = {}
        self._associations: dict[UUID, dict[UUID, Edge]] = {}
        self._incoming: dict[UUID, set[Edge]] = {}
        self._outgoing: dict[UUID, set[Edge]] = {}
        self._dirty: set[UUID] = set()
        self.similarity_threshold = similarity_threshold
        self._history: dict[UUID, list[Entity]] = {}
        self._processed_entities: dict[
            _IngestionKey, tuple[Resolution, UUID | None]
        ] = {}
        self._conflict_records: list[ConflictRecord] = []
        self._review_decisions: dict[_IngestionKey, ReviewDecision] = {}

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

    def update_entity(self, entity_id: UUID, incoming: Entity) -> None:
        outgoing = self.get_entity(entity_id)
        if outgoing is None:
            raise ValueError("entity_id doesn't exist")
        new_entity = replace(incoming, id=outgoing.id, updated_at=datetime.now(UTC))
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
            entity.id
            for entity in self._nodes.values()
            if entity.context_id == message.id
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
            raise ValueError(
                "Message ID already linked to different content or entities."
            )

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
            c_s = cosine_similarity(entity.embedding, n_i.embedding)
            if c_s >= self.similarity_threshold:
                proposed_edges.append(
                    Edge(entity.id, n_i.id, EdgeType.ASSOCIATION, c_s)
                )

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
        self, embedding: tuple[float, ...], k: int = 5, exclude_id: UUID | None = None
    ) -> list[tuple[Entity, float]]:
        if k <= 0:
            raise ValueError("k must be positive")
        neighbors: list[tuple[Entity, float]] = []

        for node in self._nodes.values():
            if node.embedding is None or exclude_id == node.id:
                continue
            neighbors.append((node, cosine_similarity(embedding, node.embedding)))
        neighbors.sort(key=lambda pair: pair[1], reverse=True)
        return neighbors[:k]

    def detect_conflicts(
        self,
        entity: Entity,
        assessor: ConflictAssessor,
        k: int = 5,
    ) -> list[tuple[Entity, ConflictType]]:
        if entity.embedding is None:
            raise ValueError("Entity doesn't have an embedding.")
        neighbors = self.nearest_neighbors(entity.embedding, k, entity.id)
        candidates = [node for node, _ in neighbors]
        # A same-ID correction gets checked in addition to the k nearest neighbors.
        existing = self._nodes.get(entity.id)
        if existing is not None:
            candidates.append(existing)

        conflicting_neighbors: list[tuple[Entity, ConflictType]] = []
        for candidate in candidates:
            c_type = assessor(entity, candidate)
            if c_type != ConflictType.NONE:
                conflicting_neighbors.append((candidate, c_type))
        return conflicting_neighbors

    def resolve_conflict(
        self, incoming: Entity, existing: Entity, c_type: ConflictType
    ) -> Resolution:
        return conflicts.resolve_conflict(incoming, existing, c_type)

    def assess_ingestion(
        self,
        entity: Entity,
        assessor: ConflictAssessor,
        k: int = 5,
    ) -> dict[UUID, Resolution]:
        _, assessments = self._assess_conflicts(entity, assessor, k)
        return assessments

    def reconcile_resolutions(
        self, assessments: dict[UUID, Resolution]
    ) -> tuple[Resolution, UUID | None]:
        return conflicts.reconcile_resolutions(assessments)

    def history(self, entity_id: UUID) -> tuple[Entity, ...]:
        return tuple(self._history.get(entity_id, ()))

    def ingest(
        self,
        entity: Entity,
        assessor: ConflictAssessor,
        k: int = 5,
    ) -> Resolution:
        """Apply one incoming fact and replay its decision on identical retries."""
        key = _ingestion_key(entity)
        previous = self._processed_entities.get(key)
        if previous is not None:
            return previous[0]

        # A caller may also supply a node stored directly via add_entity().
        existing = self._nodes.get(entity.id)
        if existing is not None and _ingestion_key(existing) == key:
            self._processed_entities[key] = Resolution.UPDATE, existing.id
            return Resolution.UPDATE

        detected, assessments = self._assess_conflicts(
            entity=entity, assessor=assessor, k=k
        )
        resolution, target_id = self.reconcile_resolutions(assessments)
        if resolution is Resolution.UPDATE:
            if existing is not None and target_id != entity.id:
                # The incoming UUID is occupied and the assessor did not match it.
                resolution = Resolution.REVIEW
                detected.append((existing, ConflictType.NONE))
            elif target_id is None:
                self.add_entity(entity)
                target_id = entity.id
            else:
                self.update_entity(target_id, entity)

        # Only record completed decisions so a failed assessment or write can retry.
        self._processed_entities[key] = resolution, target_id
        for candidate, conflict_type in detected:
            self._conflict_records.append(
                ConflictRecord(
                    incoming=entity,
                    existing=candidate,
                    conflict_type=conflict_type,
                    resolution=resolution,
                )
            )
        return resolution

    def conflict_records(self) -> tuple[ConflictRecord, ...]:
        return tuple(self._conflict_records)

    def _assess_conflicts(
        self, entity: Entity, assessor: ConflictAssessor, k: int = 5
    ) -> tuple[list[tuple[Entity, ConflictType]], dict[UUID, Resolution]]:
        """Keep the original candidates and classifications alongside their decisions."""
        detected = self.detect_conflicts(entity, assessor, k)
        assessments = {
            candidate.id: self.resolve_conflict(entity, candidate, c_type)
            for candidate, c_type in detected
        }
        return detected, assessments

    def pending_reviews(self) -> tuple[ConflictRecord, ...]:
        return tuple(
            record
            for record in self._conflict_records
            if record.resolution is Resolution.REVIEW
        )

    def review_decisions(self):
        return tuple(self._review_decisions.values())
