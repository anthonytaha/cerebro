import unittest
from dataclasses import replace
from datetime import timedelta
from unittest.mock import Mock, call

from cerebro import ConflictType, Entity, MemoryGraph, MemoryType, Resolution


class ConflictTests(unittest.TestCase):
    def setUp(self):
        self.graph = MemoryGraph()
        self.paris = Entity("Lives in Paris", MemoryType.PERSONA, 0.7, (1, 0))
        self.lyon = Entity("Lives in Lyon", MemoryType.PERSONA, 0.9, (0, 1))
        self.graph.add_entity(self.paris)
        self.graph.mark_clean(self.paris.id)

    def test_assessment_keeps_each_classification_without_repeating_calls(self):
        other = Entity("May live in Nice", MemoryType.PERSONA, 0.8, (0, 1))
        self.graph.add_entity(other)
        assess = Mock(side_effect=[ConflictType.UNCERTAIN, ConflictType.SEMANTIC])

        detected, decisions = self.graph._assess_conflicts(self.lyon, assess)

        self.assertEqual(
            detected,
            [(other, ConflictType.UNCERTAIN), (self.paris, ConflictType.SEMANTIC)],
        )
        self.assertEqual(
            decisions, {other.id: Resolution.REVIEW, self.paris.id: Resolution.UPDATE}
        )
        self.assertEqual(
            assess.call_args_list, [call(self.lyon, other), call(self.lyon, self.paris)]
        )
        self.assertFalse(self.graph.conflict_records())

    def test_correction_and_retry_keep_one_active_fact(self):
        assess = Mock(return_value=ConflictType.SEMANTIC)
        self.assertEqual(self.graph.ingest(self.lyon, assess), Resolution.UPDATE)
        self.assertEqual(self.graph.dirty_nodes(), {self.paris.id})
        self.graph.mark_clean(self.paris.id)
        retry = replace(
            self.lyon, updated_at=self.lyon.updated_at + timedelta(seconds=1)
        )
        self.assertEqual(self.graph.ingest(retry, assess), Resolution.UPDATE)
        assess.assert_called_once_with(self.lyon, self.paris)
        matches = self.graph.nearest_neighbors(self.lyon.embedding)
        self.assertEqual(
            [(node.id, node.content) for node, _ in matches],
            [(self.paris.id, self.lyon.content)],
        )
        self.assertEqual(self.graph.history(self.paris.id), (self.paris,))
        self.assertEqual(self.graph.dirty_nodes(), set())

    def test_same_id_is_checked_in_addition_to_nearest_neighbor(self):
        neighbor = Entity("Visited Lyon", MemoryType.EVENT, 0.8, (0, 1))
        self.graph.add_entity(neighbor)
        weaker = replace(self.lyon, id=self.paris.id, confidence=0.5)
        assess = Mock(side_effect=[ConflictType.NONE, ConflictType.SEMANTIC])
        self.assertEqual(self.graph.ingest(weaker, assess, k=1), Resolution.REJECT)
        self.assertEqual(
            assess.call_args_list, [call(weaker, neighbor), call(weaker, self.paris)]
        )
        self.assertEqual(self.graph.get_entity(self.paris.id), self.paris)
        self.assertEqual(self.graph.history(self.paris.id), ())

    def test_same_id_change_without_contradiction_queues_one_review(self):
        incoming = replace(self.paris, confidence=0.8)
        assess = Mock(return_value=ConflictType.NONE)

        self.assertEqual(self.graph.ingest(incoming, assess), Resolution.REVIEW)
        self.assertEqual(self.graph.ingest(incoming, assess), Resolution.REVIEW)

        assess.assert_called_once_with(incoming, self.paris)
        reviews = self.graph.pending_reviews()
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews, self.graph.conflict_records())
        self.assertEqual(reviews[0].existing, self.paris)
        self.assertEqual(reviews[0].incoming, incoming)
        self.assertIs(reviews[0].conflict_type, ConflictType.NONE)
        self.assertEqual(self.graph.get_entity(self.paris.id), self.paris)
        self.assertEqual(self.graph.history(self.paris.id), ())
        self.assertEqual(self.graph.dirty_nodes(), set())

    def test_tie_and_uncertainty_leave_the_graph_unchanged(self):
        tie = replace(self.lyon, confidence=self.paris.confidence)
        for incoming, kind in (
            (tie, ConflictType.SEMANTIC),
            (self.lyon, ConflictType.UNCERTAIN),
        ):
            with self.subTest(kind=kind):
                result = self.graph.ingest(incoming, Mock(return_value=kind))
                self.assertEqual(result, Resolution.REVIEW)
                self.assertEqual(
                    self.graph.nearest_neighbors(self.paris.embedding),
                    [(self.paris, 1.0)],
                )
                self.assertEqual(self.graph.dirty_nodes(), set())

    def test_multiple_targets_do_not_partially_update(self):
        other = Entity("Lives in Nice", MemoryType.PERSONA, 0.8, (0, 1))
        self.graph.add_entity(other)
        self.graph.mark_clean(other.id)
        for confidence, expected in (
            (0.95, Resolution.REVIEW),
            (0.75, Resolution.REVIEW),
            (0.5, Resolution.REJECT),
        ):
            with self.subTest(confidence=confidence):
                incoming = replace(self.lyon, confidence=confidence)
                result = self.graph.ingest(
                    incoming, Mock(return_value=ConflictType.SEMANTIC)
                )
                self.assertEqual(result, expected)
                self.assertEqual(self.graph.dirty_nodes(), set())
                for entity in (self.paris, other):
                    self.assertEqual(self.graph.get_entity(entity.id), entity)
                    self.assertEqual(self.graph.history(entity.id), ())

    def test_unrelated_fact_is_inserted(self):
        other = Entity("Has a dog", MemoryType.PERSONA, 0.8, (0, 1))
        self.assertEqual(
            self.graph.ingest(other, Mock(return_value=ConflictType.NONE)),
            Resolution.UPDATE,
        )
        self.assertEqual(self.graph.get_entity(other.id), other)
        self.assertEqual(self.graph.get_entity(self.paris.id), self.paris)
