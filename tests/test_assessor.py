import unittest
from unittest.mock import Mock

from cerebro import (
    CONFLICT_PROMPT,
    ConflictType,
    Entity,
    LLMConflictAssessor,
    MemoryGraph,
    MemoryType,
    Resolution,
)


class AssessorTests(unittest.TestCase):
    def setUp(self):
        self.existing = Entity("Lives in Paris", MemoryType.PERSONA, 0.7, (1, 0))
        self.incoming = Entity("Lives in Lyon", MemoryType.PERSONA, 0.9, (0, 1))

    def test_default_prompt_and_label_parsing(self):
        for kind in ConflictType:
            with self.subTest(kind=kind):
                complete = Mock(return_value=f" {kind.value.upper()}\n")
                assessor = LLMConflictAssessor(complete)
                self.assertIs(assessor(self.incoming, self.existing), kind)
                complete.assert_called_once_with(
                    CONFLICT_PROMPT.format(
                        incoming=self.incoming.content, existing=self.existing.content
                    )
                )

    def test_custom_prompt_substitutes_each_field_once(self):
        complete = Mock(return_value="none")
        assessor = LLMConflictAssessor(complete, "{incoming} vs {existing}")
        literal = Entity("Literal {existing}", MemoryType.EVENT, 0.8, (0, 1))
        assessor(literal, self.existing)
        complete.assert_called_once_with("Literal {existing} vs Lives in Paris")

    def test_invalid_templates_are_rejected(self):
        for prompt in (
            " ",
            "{incoming}",
            "{{incoming}} {existing}",
            "{incoming} {existing} {other}",
        ):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                LLMConflictAssessor(Mock(), prompt)

    def test_failed_second_assessment_allows_a_clean_retry(self):
        for invalid, error in (
            ("unknown", ValueError),
            (" ", ValueError),
            (None, TypeError),
            (TimeoutError(), TimeoutError),
        ):
            with self.subTest(invalid=invalid):
                graph = MemoryGraph()
                neighbor = Entity("Works in Lyon", MemoryType.EVENT, 0.8, (0, 1))
                for node in (self.existing, neighbor):
                    graph.add_entity(node)
                    graph.mark_clean(node.id)
                complete = Mock(side_effect=["semantic", invalid, "none", "semantic"])
                assessor = LLMConflictAssessor(complete)
                with self.assertRaises(error):
                    graph.ingest(self.incoming, assessor)
                self.assertEqual(graph.dirty_nodes(), set())
                self.assertEqual(graph.get_entity(neighbor.id), neighbor)
                self.assertEqual(graph.get_entity(self.existing.id), self.existing)
                self.assertEqual(
                    graph.ingest(self.incoming, assessor), Resolution.UPDATE
                )
                self.assertEqual(graph.history(self.existing.id), (self.existing,))
