# Cerebro

Cerebro is a Python library for long-term agent memory. Its goal is to answer **what do we believe, when was it true, and what evidence supports it?** Applications decide how to act on those answers.

**Early prototype.** [`main.py`](main.py) defines `Observation`, `Claim`, `Reference` and `Relation`. The [memory system spec](docs/memory-system.md) describes the planned engine and acceptance tests.

## Why separate evidence from belief?

Two statements can give the same current city but different histories.

- “I moved from Paris to Berlin.” The Berlin claim `SUPERSEDES` the Paris claim. Paris remains a former home.
- “I meant Berlin. I never lived in Paris.” The Berlin claim `CORRECTS` the earlier statement. That statement no longer supports Paris as a former home.

| Layer | What it represents |
| --- | --- |
| Observation | Immutable original text, source, generated UUID and receipt time |
| Claim | A subject, predicate and object linked to an observation, with a start date if known and zero or more references to other claims |
| Belief (planned) | Cerebro’s assessment of what the evidence supports and with what confidence |

Track **valid time** separately from **revision time**. A March move reported in April changes the answer for March while preserving what the system knew in March.

## Planned architecture

1. **Ingest.** Accept structured claims from the caller or an optional extractor. Generated UUIDs identify observations. Retried requests need a separate deduplication mechanism.
2. **Interpret.** One configurable ontology per instance resolves predicate aliases and enforces types, dates and allowed concurrent values. Start with a registry behind an internal Python protocol.
3. **Revise.** Check the full subject–predicate timeline and related graph neighbors. Apply revisions atomically. Surface disputed alternatives with evidence regardless of arrival order.
4. **Retrieve.** Start with exact current and historical queries. Later, combine semantic search with traversal across events, personas and relationships. Keep prerequisite links separate from semantic associations.

## Where to resume

Design `Belief` next. Start with a claim ID, a confidence score and the assessment time. MOSAIC §3.6 treats confidence and the probability distribution over possible values separately. Defer Bayesian updates until the prototype handles competing values.

For the **first integration test**, submit the same overlapping residence claims in both orders. A single-residence ontology should report a dispute. A multiple-residence ontology should accept both.

Add persistence, embeddings, graph retrieval and extraction later through replaceable adapters.
