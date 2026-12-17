# Cerebro memory system

Cerebro is a reusable Python library. It records evidence, maintains structured beliefs and retrieves relevant memories across sessions. Applications control agent behavior.

## What Cerebro stores

- **Observations** preserve original text, source and receipt time.
- **Claims** express a subject, predicate and object. Each links to one observation. Pass `valid_from=None` when the start date is unknown.
- **References** link a claim to zero or more other claims. Each pairs a target UUID with a `Relation`.
- **Beliefs** track status, confidence, supporting evidence, validity dates and revision history.
- **The memory graph** links events, personas and relationships using stable IDs. Keep prerequisite links separate from semantic associations.

## Linking entities from one message

Use one `Observation` per message. Set `context_id` to its ID on each extracted entity. Call `link_message()` once the entire group is in the graph so the hub is independent of insertion order.

```python
from cerebro import Entity, MemoryGraph, MemoryType, Observation

graph = MemoryGraph()
message = Observation("I moved to Paris with my sister Emma.", "chat")
move = Entity("Moved to Paris", MemoryType.EVENT, 0.9, (1, 0, 0), context_id=message.id)
emma = Entity("Emma is my sister", MemoryType.RELATIONSHIP, 0.9, (0, 1, 0), context_id=message.id)
home = Entity("Lives in Paris", MemoryType.PERSONA, 0.8, (0, 0, 1), context_id=message.id)
for entity in (move, emma, home):
    graph.add_entity(entity)

graph.link_message(message)
assert graph.get_hyperedge(message.id).content == message.content
assert graph.cooccurrence_neighbors(emma.id) == {move.id, home.id}
assert graph.associations(emma.id) == set()  # The example vectors are orthogonal.
```

Each `HyperEdge` preserves the message text and its distinct entity IDs. Fewer than two participants produce no link. To link previously stored entities across multiple messages, pass a complete `HyperEdge(message.id, message.content, frozenset(entity_ids))` to `graph.add_hyperedge()` for each message.

Cerebro follows MOSAIC's [directed star construction](https://github.com/Conan-guo/mosaic/blob/0632c409e9adb7121254de5c0f4fe9b572b5f22a/mosaic/src/graph/dual/hyperedge.py#L30-L54) using UUID strings for ordering. The smallest ID points to each other participant through an unweighted prerequisite edge. This direction comes from ID ordering and conveys no chronology. For retrieval, [all participants are neighbors](https://github.com/Conan-guo/mosaic/blob/0632c409e9adb7121254de5c0f4fe9b572b5f22a/mosaic/src/data/graph.py#L953-L968). Cosine similarity alone determines automatic semantic associations.

Replaying the same message group has no effect. Reusing the ID with different content or membership, referencing a missing entity, or creating a prerequisite cycle rejects the entire group before any links or dirty flags change.

## Claim relationships

Read each row from the new claim to the referenced claim. A claim can support one claim while correcting another.

| Relation | Meaning |
| --- | --- |
| `SUPPORTS` | Adds evidence for the target. |
| `CONTRADICTS` | Disputes the target without deciding which claim is true. |
| `SUPERSEDES` | Replaces the target from an effective date, preserving its earlier validity. |
| `CORRECTS` | Identifies an error in the target. Independent evidence remains available. |

## Writing memory

1. Accept caller-supplied claims or use an optional extractor. Ignore identical retries. Reject conflicting reuse of observation and claim IDs.
2. Resolve aliases and validate types, dates and allowed concurrent values through a configurable registry behind an internal protocol.
3. Check the full timeline for the subject and predicate. Use graph neighbors to find related conflicts. Flag uncertain claims for review.
4. Apply revisions atomically. Record both effective and revision times. Recompute affected neighbors.

## Reading memory

Return current or historical beliefs with evidence. Allow callers to ask what Cerebro knew at an earlier date. Show disputed alternatives together. Exclude unconfirmed claims from factual answers.

Support exact lookup and semantic search. Rank matching memories and follow graph links for related context.

## Acceptance tests

- The same overlapping residences produce a dispute under a single-residence rule and two accepted homes under a multiple-residence rule, regardless of arrival order.
- A move preserves the former home. Correcting the only claim supporting it removes it from corrected history.
- A late March move preserves a confirmed May move.
- After restart, a historical query returns the same beliefs and evidence.
