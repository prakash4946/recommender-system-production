
"""Synthetic implicit-feedback interactions.

Users and items each have a true latent factor vector (dim 16) plus a
category affinity: every user prefers 1-2 of 8 item categories. A user's
positive items are sampled proportionally to softmax(true score / T), so
the data contain recoverable structure but also noise -- like real clicks.
All data are simulated; no real user behaviour is used.
"""
from __future__ import annotations
import numpy as np

N_CATEGORIES = 8


def make_interactions(n_users: int = 400, n_items: int = 600,
                      positives_per_user: int = 40, test_per_user: int = 8,
                      seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    dim = 16
    user_factors = rng.normal(0, 1, (n_users, dim))
    item_factors = rng.normal(0, 1, (n_items, dim))
    item_category = rng.integers(0, N_CATEGORIES, n_items)
    item_quality = rng.normal(0, 0.6, n_items)  # global popularity driver
    user_pref = np.zeros((n_users, N_CATEGORIES))
    for u in range(n_users):
        cats = rng.choice(N_CATEGORIES, size=2, replace=False)
        user_pref[u, cats] = rng.uniform(0.8, 1.6, size=2)

    scores = (user_factors @ item_factors.T) / np.sqrt(dim) \
        + user_pref[:, item_category] + item_quality[None, :]
    train, test = {}, {}
    for u in range(n_users):
        probs = np.exp((scores[u] - scores[u].max()) / 0.7)
        probs /= probs.sum()
        chosen = rng.choice(n_items, size=positives_per_user,
                            replace=False, p=probs)
        rng.shuffle(chosen)
        test[u] = set(chosen[:test_per_user].tolist())
        train[u] = set(chosen[test_per_user:].tolist())
    popularity = np.zeros(n_items)
    for items in train.values():
        for i in items:
            popularity[i] += 1
    return {"train": train, "test": test, "item_category": item_category,
            "item_quality": item_quality, "user_pref": user_pref,
            "popularity": popularity, "n_users": n_users, "n_items": n_items}
