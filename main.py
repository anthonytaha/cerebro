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

