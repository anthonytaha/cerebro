# Cerebro

Cerebro is a Python library for long-term agent memory. Its goal is to answer **what do we believe, when was it true, and what evidence supports it?** Applications decide how to act on those answers.

## Getting started

Cerebro uses Python 3.11 or newer and has no third-party runtime dependencies. You can import it directly from the repository root. To install it into a virtual environment, run `uv pip install .` or `python -m pip install .`.

```python
from cerebro import Entity, MemoryGraph, MemoryType

graph = MemoryGraph()
home = Entity("Lives in Paris", MemoryType.PERSONA, 0.8, (1, 0))
graph.add_entity(home)
assert graph.get_entity(home.id) == home
```

See the [memory system guide](docs/memory-system.md) for message links and the [public API](cerebro/__init__.py) for the available imports. The original `main` and `prompts` imports still work from the repository root.

## Development

The [graph](cerebro/graph.py) stores [entities and links](cerebro/models.py). The [conflict rules](cerebro/conflicts.py) decide which revisions to apply. The [assessor](cerebro/assessor.py) accepts a completion function from the application and uses a [configurable prompt](cerebro/prompts.py). [Claims and beliefs](cerebro/beliefs.py) can be used independently of the graph.

Run `python -B -m unittest discover -v` from the repository root. Tests use controlled model responses and require no API keys.
