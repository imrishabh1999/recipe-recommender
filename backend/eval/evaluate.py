"""Offline evaluation: does the hybrid engine actually beat simpler baselines?

Protocol
--------
There is no logged "user typed a pantry, then cooked X" dataset, so the test
set is derived from real interactions. For every user with enough history:

  * hold out one recipe they rated 4 or 5 (the target),
  * build a synthetic pantry from that recipe's non-staple ingredients,
    dropping a fraction of them so the task is not trivially solvable,
  * ask each system for 10 recipes and check whether the target comes back.

This mirrors the real task: a partial pantry, and one dish that is genuinely
a good answer for it. It understates absolute quality, because a recipe the
user never rated may still be an excellent recommendation and is counted as
a miss. It is fair across systems, which is what a baseline comparison needs.

Systems compared
----------------
  popularity   most-rated recipes, ignores the pantry entirely
  content      ingredient overlap only, no ratings, no diversity
  cf           item-item collaborative filtering from co-rating counts
  hybrid       the deployed engine

Metrics
-------
  Recall@10    did the held-out recipe appear
  NDCG@10      and how high up
  Coverage     share of the catalogue that ever gets recommended
  Diversity    1 - mean pairwise ingredient Jaccard within a result list
  Latency      p50 / p95 per query
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.engine import Query, RecipeEngine  # noqa: E402

K = 10
DROP_FRACTION = 0.35   # share of the target's ingredients hidden from the pantry
MIN_PANTRY = 3
MAX_PANTRY = 8


# ---------- baselines ----------


class PopularityBaseline:
    """Recommends whatever is most rated. Ignores the query completely.

    Included because it is the honest floor: any system that cannot beat it
    is not doing anything useful.
    """

    name = "popularity"

    def __init__(self, engine: RecipeEngine):
        order = np.argsort(-engine.n_ratings)
        self.ranked = [int(r) for r in order[: K * 40]]

    def recommend(self, engine, q):
        return self.ranked[:K]


class ContentBaseline:
    """Pure ingredient overlap, unweighted. No ratings, no diversity, no
    constraint handling -- isolates how much the rest of the engine adds."""

    name = "content"

    def recommend(self, engine, q):
        rows = engine._candidates(q)
        scored = []
        for row in rows:
            row = int(row)
            ing = engine.ing_sets[row]
            if not ing:
                continue
            scored.append((row, len(ing & q.ingredient_ids) / len(ing)))
        scored.sort(key=lambda x: -x[1])
        return [r for r, _ in scored[:K]]


class CFBaseline:
    """Item-item collaborative filtering over co-rating counts.

    Users who rated one of the pantry-matching recipes highly also rated
    these. Knows nothing about ingredients beyond the seed lookup, which is
    exactly why it struggles on a cold pantry.
    """

    name = "cf"

    def __init__(self, engine: RecipeEngine, interactions: pd.DataFrame):
        id_to_row = {rid: r for r, rid in enumerate(engine.recipes["id"])}
        liked = interactions[interactions["rating"] >= 4]
        by_user: dict[int, list[int]] = defaultdict(list)
        for uid, rid in zip(liked["user_id"], liked["recipe_id"]):
            row = id_to_row.get(rid)
            if row is not None:
                by_user[uid].append(row)

        self.co: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        for rows in by_user.values():
            if len(rows) < 2 or len(rows) > 60:
                continue  # very long histories add noise and cost
            for i, a in enumerate(rows):
                for b in rows[i + 1:]:
                    self.co[a][b] += 1
                    self.co[b][a] += 1

    def recommend(self, engine, q):
        seeds = ContentBaseline().recommend(engine, q)[:5]
        scores: dict[int, float] = defaultdict(float)
        for rank, seed in enumerate(seeds):
            weight = 1.0 / (1 + rank)
            for other, count in self.co.get(seed, {}).items():
                scores[other] += weight * count
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        out = [r for r, _ in ranked[:K]]
        # Cold start: no co-rating signal at all, fall back to the seeds.
        return out if out else seeds


class HybridSystem:
    """The engine that is actually deployed."""

    name = "hybrid"

    def recommend(self, engine, q):
        id_to_row = engine._eval_id_to_row
        return [id_to_row[r.recipe_id] for r in engine.recommend(q)]


# ---------- metrics ----------


def ndcg_at_k(hit_rank: int | None) -> float:
    """Binary relevance with a single relevant item, so DCG is 1/log2(rank+1)
    and the ideal DCG is 1."""
    if hit_rank is None:
        return 0.0
    return 1.0 / math.log2(hit_rank + 2)


def intra_list_diversity(engine: RecipeEngine, rows: list[int]) -> float:
    if len(rows) < 2:
        return 0.0
    sims = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            sims.append(engine._jaccard(engine.ing_sets[a], engine.ing_sets[b]))
    return 1.0 - (sum(sims) / len(sims))


# ---------- test set ----------


def build_cases(engine: RecipeEngine, interactions: pd.DataFrame, n: int, seed: int):
    rng = random.Random(seed)
    id_to_row = {rid: r for r, rid in enumerate(engine.recipes["id"])}
    liked = interactions[interactions["rating"] >= 4]

    by_user: dict[int, list[int]] = defaultdict(list)
    for uid, rid in zip(liked["user_id"], liked["recipe_id"]):
        row = id_to_row.get(rid)
        if row is not None:
            by_user[uid].append(row)

    candidates = [(u, rows) for u, rows in by_user.items() if len(rows) >= 2]
    rng.shuffle(candidates)

    cases = []
    for _, rows in candidates:
        target = rng.choice(rows)
        ing = sorted(engine.ing_sets[target] - engine._staple_ids)
        if len(ing) < MIN_PANTRY + 1:
            continue
        keep = max(MIN_PANTRY, int(round(len(ing) * (1 - DROP_FRACTION))))
        pantry = set(rng.sample(ing, min(keep, MAX_PANTRY)))
        if len(pantry) < MIN_PANTRY:
            continue
        cases.append({"pantry": pantry, "target": target})
        if len(cases) >= n:
            break
    return cases


# ---------- runner ----------


def evaluate(data_dir: Path, n_cases: int, seed: int) -> dict:
    engine = RecipeEngine(data_dir)
    engine._eval_id_to_row = {rid: r for r, rid in enumerate(engine.recipes["id"])}
    interactions = pd.read_parquet(data_dir / "interactions.parquet")

    cases = build_cases(engine, interactions, n_cases, seed)
    systems = [
        PopularityBaseline(engine),
        ContentBaseline(),
        CFBaseline(engine, interactions),
        HybridSystem(),
    ]

    report: dict = {
        "cases": len(cases),
        "k": K,
        "corpus": engine.n_recipes,
        "systems": {},
    }

    for system in systems:
        hits, ndcgs, divs, lats = 0, [], [], []
        shown: set[int] = set()

        for case in cases:
            q = Query(ingredient_ids=set(case["pantry"]), matches=[], top_k=K)
            t0 = time.perf_counter()
            rows = system.recommend(engine, q)
            lats.append((time.perf_counter() - t0) * 1000)

            shown.update(rows)
            rank = rows.index(case["target"]) if case["target"] in rows else None
            hits += rank is not None
            ndcgs.append(ndcg_at_k(rank))
            divs.append(intra_list_diversity(engine, rows))

        report["systems"][system.name] = {
            f"recall@{K}": round(hits / len(cases), 4),
            f"ndcg@{K}": round(float(np.mean(ndcgs)), 4),
            "catalog_coverage": round(len(shown) / engine.n_recipes, 4),
            "intra_list_diversity": round(float(np.mean(divs)), 4),
            "latency_p50_ms": round(float(np.percentile(lats, 50)), 1),
            "latency_p95_ms": round(float(np.percentile(lats, 95)), 1),
        }

    return report


def as_markdown(report: dict) -> str:
    head = (
        f"Evaluated on {report['cases']} held-out cases over "
        f"{report['corpus']:,} recipes, k={report['k']}.\n\n"
    )
    cols = ["recall@10", "ndcg@10", "catalog_coverage", "intra_list_diversity",
            "latency_p50_ms", "latency_p95_ms"]
    lines = ["| system | " + " | ".join(cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for name, m in report["systems"].items():
        lines.append("| " + name + " | " + " | ".join(str(m[c]) for c in cols) + " |")
    return head + "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--cases", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="eval_report.json")
    args = ap.parse_args()

    rep = evaluate(Path(args.data), args.cases, args.seed)
    Path(args.out).write_text(json.dumps(rep, indent=2))
    Path(args.out).with_suffix(".md").write_text(as_markdown(rep))
    print(as_markdown(rep))
