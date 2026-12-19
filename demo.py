
"""Train the two-tower retriever + ranker and compare against popularity.

Pipeline per user: retrieve 50 candidates from the embedding index
(excluding train items), re-rank with the feature ranker, serve top 10.
Writes results.json.
"""
import json
from pathlib import Path
import numpy as np

from src.data import make_interactions
from src.model import FeatureRanker, TwoTowerRetrieval, evaluate

CANDIDATES = 50
K = 10


def category_affinity(data):
    """User-category affinity estimated from train history only (no leakage
    of the generator's true preferences into the ranker)."""
    aff = np.zeros((data["n_users"], 8))
    for u, items in data["train"].items():
        for i in items:
            aff[u, data["item_category"][i]] += 1
        aff[u] /= max(1, len(items))
    return aff


def candidate_features(model, data, affinity, user, items):
    retrieval = model.item_emb[items] @ model.user_emb[user]
    return FeatureRanker.features(
        retrieval, data["popularity"][items],
        affinity[user, data["item_category"][items]],
        data["popularity"][items] / data["n_users"])


def main() -> None:
    data = make_interactions()
    model = TwoTowerRetrieval(data["n_users"], data["n_items"], dim=32)
    losses = model.train_bpr(data["train"], epochs=60)
    print(f"BPR loss: {losses[0]:.4f} -> {losses[-1]:.4f}")

    # Train ranker on train positives vs random negatives.
    affinity = category_affinity(data)
    rng = np.random.default_rng(9)
    X_rows, y_rows = [], []
    for u, items in data["train"].items():
        pos = sorted(items)
        neg = [int(rng.integers(data["n_items"])) for _ in pos]
        X_rows.append(candidate_features(model, data, affinity, u, np.array(pos + neg)))
        y_rows.append(np.array([1] * len(pos) + [0] * len(neg), dtype=float))
    ranker = FeatureRanker()
    ranker.fit(np.vstack(X_rows), np.concatenate(y_rows))

    def retrieval_only(u):
        return model.retrieve(u, K, exclude=data["train"][u])

    def full_pipeline(u):
        cands = model.retrieve(u, CANDIDATES, exclude=data["train"][u])
        scores = ranker.score(candidate_features(model, data, affinity, u, np.array(cands)))
        return [cands[i] for i in np.argsort(-scores)][:K]

    popularity_order = np.argsort(-data["popularity"]).tolist()

    def popularity_baseline(u):
        return [i for i in popularity_order if i not in data["train"][u]][:K]

    results = {
        "data": "synthetic implicit feedback (400 users, 600 items, 32 train / 8 test positives per user)",
        "bpr_loss_first_epoch": round(losses[0], 4),
        "bpr_loss_last_epoch": round(losses[-1], 4),
        "ranker_weights_standardised": [round(float(x), 3) for x in ranker.w],
        "ranker_feature_order": ["retrieval_score", "log_popularity",
                                 "category_affinity_from_history", "item_interaction_rate"],
        "popularity_baseline": evaluate(popularity_baseline, data, K),
        "retrieval_only": evaluate(retrieval_only, data, K),
        "retrieval_plus_ranker": evaluate(full_pipeline, data, K),
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    for name in ("popularity_baseline", "retrieval_only", "retrieval_plus_ranker"):
        print(name, results[name])
    print("Wrote results.json")


if __name__ == "__main__":
    main()
