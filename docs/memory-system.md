# Cerebro memory system

Cerebro is a reusable Python library. It records evidence, maintains structured beliefs and retrieves relevant memories across sessions. Applications control agent behavior.

## What Cerebro stores

- **Observations** preserve original text, source and receipt time.
- **Claims** express a subject, predicate and object. Each links to one observation. Pass `valid_from=None` when the start date is unknown.
- **References** link a claim to zero or more other claims. Each pairs a target UUID with a `Relation`.
- **Beliefs** track status, confidence, supporting evidence, validity dates and revision history.
- **The memory graph** links events, personas and relationships using stable IDs. Keep prerequisite links separate from semantic associations.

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

## Build order

Start in memory with structured input and exact lookup. Then add persistence, embeddings, graph retrieval and extraction through replaceable adapters.

## Acceptance tests

- The same overlapping residences produce a dispute under a single-residence rule and two accepted homes under a multiple-residence rule, regardless of arrival order.
- A move preserves the former home. Correcting the only claim supporting it removes it from corrected history.
- A late March move preserves a confirmed May move.
- After restart, a historical query returns the same beliefs and evidence.
