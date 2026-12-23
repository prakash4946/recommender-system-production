import time
import unittest

from src.model import TwoTowerRetrieval


class TestDenseUserNegativeSampling(unittest.TestCase):
    def test_user_with_all_items_returns_promptly(self):
        # Regression: rejection sampling looped forever when a user had
        # interacted with every item (no valid negative exists).
        model = TwoTowerRetrieval(n_users=2, n_items=10, dim=4)
        train = {0: set(range(10)), 1: {1, 2, 3}}
        start = time.perf_counter()
        losses = model.train_bpr(train, epochs=5)
        self.assertLess(time.perf_counter() - start, 5.0)
        self.assertEqual(len(losses), 5)  # user 1 still trains

    def test_all_users_dense_returns_empty(self):
        model = TwoTowerRetrieval(n_users=1, n_items=5, dim=4)
        losses = model.train_bpr({0: set(range(5))}, epochs=3)
        self.assertEqual(losses, [])

    def test_near_dense_user_trains(self):
        model = TwoTowerRetrieval(n_users=1, n_items=20, dim=4)
        losses = model.train_bpr({0: set(range(19))}, epochs=3)
        self.assertEqual(len(losses), 3)


if __name__ == "__main__":
    unittest.main()
