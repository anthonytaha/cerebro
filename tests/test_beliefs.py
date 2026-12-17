import unittest
from dataclasses import replace
from uuid import uuid4

from cerebro import Belief, Claim, bayesian_update


class BeliefTests(unittest.TestCase):
    def setUp(self):
        self.prior = Belief("Ada", "home", {"Paris": 0.5, "Lyon": 0.5})
        self.claim = Claim("Ada", "home", "Lyon", 0.6, None, uuid4())

    def test_update_preserves_prior_and_applies_evidence_once(self):
        likelihood = {"Paris": 0.2, "Lyon": 0.8}
        posterior = self.prior.update(likelihood, self.claim.id)
        self.assertEqual(self.prior.most_likely(), ("Paris", "Lyon"))
        self.assertEqual(posterior.most_likely(), ("Lyon",))
        self.assertAlmostEqual(posterior.distribution["Lyon"], 0.8)
        self.assertEqual(posterior.evidence, (self.claim.id,))
        self.assertIs(posterior.update(likelihood, self.claim.id), posterior)

    def test_confirmation_includes_both_thresholds(self):
        self.assertAlmostEqual(self.prior.entropy(), 1.0)
        self.assertTrue(self.claim.is_confirmed(self.prior, max_entropy=1.0))
        self.assertFalse(self.claim.is_confirmed(self.prior, max_entropy=0.99))
        weaker = replace(self.claim, confidence=0.59)
        self.assertFalse(weaker.is_confirmed(self.prior, max_entropy=1.0))

    def test_impossible_and_mismatched_likelihoods_fail(self):
        for likelihood in ({"Lyon": 1.0}, {"Paris": 0.0, "Lyon": 0.0}):
            with self.subTest(likelihood=likelihood), self.assertRaises(ValueError):
                bayesian_update(self.prior.distribution, likelihood)
