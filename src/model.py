
"""Two-tower retrieval + feature ranking, trained from scratch in numpy.

Retrieval tower: user and item embedding tables (the "towers" here are
embedding lookups, the standard first stage of production recommenders)
trained with Bayesian Personalised Ranking (BPR) on implicit feedback.
Candidate generation is an exact inner-product index over item embeddings
(the small-scale stand-in for an ANN index such as FAISS/ScaNN).

Ranking stage: a logistic-regression scorer over candidate features
[retrieval score, log popularity, category affinity from history,
item interaction rate],
trained by full-batch gradient descent on train positives vs sampled
negatives. This mirrors production systems where retrieval optimises
recall and a feature-rich ranker optimises ordering.
"""
from __future__ import annotations
import time
import numpy as np


class TwoTowerRetrieval:
    def __init__(self, n_users: int, n_items: int, dim: int = 32, seed: int = 3):
        rng = np.random.default_rng(seed)
        self.user_emb = rng.normal(0, 0.1, (n_users, dim))
        self.item_emb = rng.normal(0, 0.1, (n_items, dim))
        self.n_users, self.n_items, self.dim = n_users, n_items, dim

    def train_bpr(self, train: dict, epochs: int = 60, lr: float = 0.05,
                  reg: float = 1e-4, seed: int = 5) -> list[float]:
        """BPR: maximise log sigmoid(score(pos) - score(neg)) per triple."""
        rng = np.random.default_rng(seed)
        # Precompute each user's negative candidates once. Rejection
        # sampling (retry until neg not in train[u]) never terminates
        # for a dense user who has interacted with every item, and is
        # arbitrarily slow as density approaches 100%.
        candidates = {
            u: np.array([i for i in range(self.n_items) if i not in items],
                        dtype=int)
            for u, items in train.items()
        }
        pairs = [(u, i) for u, items in train.items() for i in items
                 if len(candidates[u]) > 0]
        if not pairs:
            return []
        losses = []
        for _ in range(epochs):
            rng.shuffle(pairs)
            total = 0.0
            for u, pos in pairs:
                neg = int(candidates[u][rng.integers(len(candidates[u]))])
                xu, xp, xn = self.user_emb[u], self.item_emb[pos], self.item_emb[neg]
                diff = float(xu @ xp - xu @ xn)
                g = 1.0 / (1.0 + np.exp(diff))  # d(-log sigmoid(diff))/d(diff) = -g
                total += -np.log(1.0 / (1.0 + np.exp(-diff)) + 1e-12)
                self.user_emb[u] += lr * (g * (xp - xn) - reg * xu)
                self.item_emb[pos] += lr * (g * xu - reg * xp)
                self.item_emb[neg] += lr * (-g * xu - reg * xn)
            losses.append(total / len(pairs))
        return losses

    def retrieve(self, user: int, k: int, exclude: set[int]) -> list[int]:
        """Exact inner-product candidate generation over the item index."""
        scores = self.item_emb @ self.user_emb[user]
        order = np.argsort(-scores)
        return [int(i) for i in order if int(i) not in exclude][:k]


class FeatureRanker:
    """Logistic regression over candidate features, manual gradient descent."""

    def __init__(self, n_features: int = 4):
        self.w = np.zeros(n_features)
        self.b = 0.0

    @staticmethod
    def features(retrieval_score, popularity, category_affinity, quality):
        return np.column_stack([retrieval_score, np.log1p(popularity),
                                category_affinity, quality])

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 300,
            lr: float = 0.1) -> None:
        mu, sd = X.mean(0), X.std(0) + 1e-9
        self.mu_, self.sd_ = mu, sd
        Xn = (X - mu) / sd
        for _ in range(epochs):
            p = 1.0 / (1.0 + np.exp(-(Xn @ self.w + self.b)))
            grad = Xn.T @ (p - y) / len(y)
            self.w -= lr * grad
            self.b -= lr * float(np.mean(p - y))

    def score(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mu_) / self.sd_) @ self.w + self.b


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(recommended[:k]) & relevant) / len(relevant)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    dcg = sum(1.0 / np.log2(rank + 2)
              for rank, item in enumerate(recommended[:k]) if item in relevant)
    ideal = sum(1.0 / np.log2(rank + 2)
                for rank in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def evaluate(recommend_fn, data: dict, k: int = 10) -> dict:
    recalls, ndcgs = [], []
    start = time.perf_counter()
    for u in range(data["n_users"]):
        recs = recommend_fn(u)
        recalls.append(recall_at_k(recs, data["test"][u], k))
        ndcgs.append(ndcg_at_k(recs, data["test"][u], k))
    elapsed = time.perf_counter() - start
    return {f"recall@{k}": round(float(np.mean(recalls)), 4),
            f"ndcg@{k}": round(float(np.mean(ndcgs)), 4),
            "mean_latency_ms_per_user": round(elapsed / data["n_users"] * 1000, 3)}
