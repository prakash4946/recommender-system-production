# recommender-system-production

A production-style two-stage recommender built from scratch in numpy:
**two-tower retrieval** for candidate generation, then a **feature-based
ranking stage** that re-orders candidates — the architecture used by
large-scale systems (YouTube, Pinterest, etc.), at toy scale.

All data are **synthetic** implicit feedback: 400 users × 600 items, where
positives are sampled from true latent-factor scores plus category
affinity and item quality, so there is real structure to recover plus
sampling noise. 32 train / 8 held-out test positives per user.

## Approach

- `src/data.py` — latent-factor interaction generator with category
  preferences and a global popularity driver.
- `src/model.py`
  - `TwoTowerRetrieval`: user/item embedding towers (dim 32) trained with
    **Bayesian Personalised Ranking** (manual SGD over positive/negative
    triples). Candidate generation is exact inner-product search over the
    item-embedding index — the small-scale stand-in for an ANN index
    (FAISS/ScaNN) in production.
  - `FeatureRanker`: logistic regression (manual gradient descent) over
    [retrieval score, log popularity, category affinity estimated
    from train history, item interaction rate].
  - Recall@k, NDCG@k and per-user latency measurement.
- `demo.py` — retrieve 50 candidates → rank → serve top 10; compares
  popularity baseline, retrieval-only, and the full pipeline.

## How to run

```bash
pip install -r requirements.txt
python3 demo.py                       # writes results.json
python3 -m unittest discover -s tests -v
```

## Actual results (from `python3 demo.py`, see `results.json`)

BPR loss fell from 0.6936 to 0.1061 over 30 epochs.
Ranker weights (standardised features: retrieval, log-popularity,
category affinity from history, item interaction rate): [2.398, 0.123, 0.395, 0.009].

| System | Recall@10 | NDCG@10 | Latency ms/user |
|---|---|---|---|
| Popularity baseline | 0.0819 | 0.0865 | 0.205 |
| Retrieval only | 0.0916 | 0.0952 | 0.492 |
| Retrieval + ranker | 0.1019 | 0.1063 | 0.493 |

Latency is exact search over 600 items on this machine, measured in the
demo; it is not comparable to ANN serving at catalogue scale.

## Limitations

- Synthetic interactions from a known latent-factor process — real click
  data have position bias, exposure bias and feedback loops, none modelled.
- Embedding-lookup towers only: no user/item side features in the towers
  (a production two-tower model feeds features through MLPs), and no cold
  start handling for new users/items.
- Exact candidate search; at millions of items this needs an ANN index
  and the recall/latency trade-off that comes with it.
- Offline Recall/NDCG on sampled positives is a proxy; production
  decisions need online A/B tests.
