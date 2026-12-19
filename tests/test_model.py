
import unittest
import numpy as np

from src.data import make_interactions
from src.model import (FeatureRanker, TwoTowerRetrieval, ndcg_at_k,
                       recall_at_k)


class TestMetrics(unittest.TestCase):
    def test_recall(self):
        self.assertEqual(recall_at_k([1, 2, 3], {2, 4}, 3), 0.5)
        self.assertEqual(recall_at_k([1, 2, 3], {2, 4}, 1), 0.0)

    def test_ndcg_perfect_and_zero(self):
        self.assertAlmostEqual(ndcg_at_k([1, 2, 3], {1, 2}, 3), 1.0)
        self.assertEqual(ndcg_at_k([5, 6, 7], {1, 2}, 3), 0.0)


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.data = make_interactions(n_users=60, n_items=120,
                                      positives_per_user=20, test_per_user=4)

    def test_train_test_disjoint(self):
        for u in range(60):
            self.assertFalse(self.data["train"][u] & self.data["test"][u])

    def test_bpr_reduces_loss_and_retrieve_excludes_train(self):
        model = TwoTowerRetrieval(60, 120, dim=16)
        losses = model.train_bpr(self.data["train"], epochs=15)
        self.assertLess(losses[-1], losses[0])
        recs = model.retrieve(0, 10, exclude=self.data["train"][0])
        self.assertEqual(len(recs), 10)
        self.assertFalse(set(recs) & self.data["train"][0])


class TestRanker(unittest.TestCase):
    def test_learns_separable_signal(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, (500, 4))
        y = (X[:, 0] + 0.5 * X[:, 2] > 0).astype(float)
        ranker = FeatureRanker()
        ranker.fit(X, y)
        acc = np.mean((ranker.score(X) > 0) == (y > 0.5))
        self.assertGreater(acc, 0.9)
        self.assertGreater(ranker.w[0], 0)


if __name__ == "__main__":
    unittest.main()
