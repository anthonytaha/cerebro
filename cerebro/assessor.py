"""Classify a pair of statements using an application-supplied completion function."""

from collections.abc import Callable
from string import Formatter

from .conflicts import ConflictType
from .models import Entity
from .prompts import CONFLICT_PROMPT


class LLMConflictAssessor:
    def __init__(
        self,
        completion_function: Callable[[str], str],
        prompt: str = CONFLICT_PROMPT,
    ) -> None:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Assessment prompt cannot be blank.")

        # Escaped braces such as {{incoming}} are literal text, not fields.
        fields = set()
        for _, name, spec, conversion in Formatter().parse(prompt):
            if name is None:
                continue
            if spec or conversion:
                raise ValueError("Assessment fields must use plain placeholders.")
            fields.add(name)
        if fields != {"incoming", "existing"}:
            raise ValueError(
                "Assessment prompt must use both {incoming} and {existing} and no other fields."
            )

        self.completion_function = completion_function
        self.prompt = prompt

    def _parse_response(self, response: str) -> ConflictType:
        if not isinstance(response, str):
            raise TypeError("Response must be a str.")
        response = response.strip().lower()
        if response == "":
            raise ValueError("Response cannot be blank.")
        return ConflictType(response)

    def _build_prompt(self, entity_incoming: Entity, entity_existing: Entity) -> str:
        return self.prompt.format(
            incoming=entity_incoming.content,
            existing=entity_existing.content,
        )

    def __call__(
        self, entity_incoming: Entity, entity_existing: Entity
    ) -> ConflictType:
        response = self.completion_function(
            self._build_prompt(entity_incoming, entity_existing)
        )
        return self._parse_response(response)
