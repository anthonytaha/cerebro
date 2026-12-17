import unittest
from dataclasses import replace
from uuid import UUID

from cerebro import Edge, EdgeType, Entity, MemoryGraph, MemoryType, Observation


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.graph = MemoryGraph()
        self.message = Observation("I moved to Paris with Emma.", "chat")
        self.move, self.paris, self.emma = [
            Entity(name, MemoryType.EVENT, 0.9, vector, self.message.id, UUID(int=i))
            for i, (name, vector) in enumerate(
                [("Move", (1, 0, 0)), ("Paris", (0, 1, 0)), ("Emma", (0, 0, 1))], 1
            )
        ]
        for node in (self.emma, self.paris, self.move):
            self.graph.add_entity(node)
            self.graph.mark_clean(node.id)

    def test_message_links_all_members_once_in_uuid_order(self):
        link = self.graph.link_message(self.message)
        self.assertEqual(self.graph.get_hyperedge(self.message.id), link)
        self.assertEqual(link.content, self.message.content)
        self.assertEqual(
            self.graph.outgoing(self.move.id),
            {
                Edge(self.move.id, self.paris.id, EdgeType.PREREQUISITE),
                Edge(self.move.id, self.emma.id, EdgeType.PREREQUISITE),
            },
        )
        self.assertEqual(
            self.graph.cooccurrence_neighbors(self.emma.id),
            {self.move.id, self.paris.id},
        )
        self.assertEqual(self.graph.associations(self.emma.id), set())
        self.assertEqual(self.graph.dirty_nodes(), link.connections)
        for member in link.connections:
            self.graph.mark_clean(member)
        self.graph.link_message(self.message)
        self.assertEqual(self.graph.dirty_nodes(), set())

    def test_cycle_rejects_entire_message_before_any_edges_are_written(self):
        reverse = Edge(self.emma.id, self.move.id, EdgeType.PREREQUISITE)
        self.graph.add_edge(reverse)
        self.graph.mark_clean(self.move.id)
        with self.assertRaises(ValueError):
            self.graph.link_message(self.message)
        self.assertEqual(self.graph.incoming(self.move.id), {reverse})
        self.assertEqual(self.graph.outgoing(self.move.id), set())
        self.assertEqual(self.graph.cooccurrence_neighbors(self.paris.id), set())
        self.assertEqual(self.graph.dirty_nodes(), set())
        with self.assertRaises(KeyError):
            self.graph.get_hyperedge(self.message.id)

    def test_update_refreshes_both_sides_of_associations(self):
        node = Entity("Trip", MemoryType.EVENT, 0.7, self.paris.embedding)
        self.graph.add_entity(node)
        for node_id in self.graph.dirty_nodes():
            self.graph.mark_clean(node_id)
        self.graph.update_entity(node.id, replace(node, embedding=self.emma.embedding))
        self.assertEqual(self.graph.associations(self.paris.id), set())
        expected = {Edge(node.id, self.emma.id, EdgeType.ASSOCIATION, 1.0)}
        self.assertEqual(self.graph.associations(node.id), expected)
        self.assertEqual(self.graph.associations(self.emma.id), expected)
        self.assertEqual(
            self.graph.dirty_nodes(), {node.id, self.paris.id, self.emma.id}
        )

    def test_invalid_embedding_update_preserves_history_and_indexes(self):
        with self.assertRaises(ValueError):
            self.graph.update_entity(
                self.paris.id, replace(self.paris, embedding=(1, 0))
            )
        self.assertEqual(self.graph.get_entity(self.paris.id), self.paris)
        self.assertEqual(self.graph.history(self.paris.id), ())
        self.assertEqual(self.graph.dirty_nodes(), set())
