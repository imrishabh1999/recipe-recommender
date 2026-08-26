"""Recommendation engine: retrieval, hybrid scoring, diversity, explanation.

Pipeline for one request:
  1. Normalize user ingredients to canonical IDs.
  2. Retrieve candidates via an inverted index (ingredient -> recipe rows).
  3. Score each candidate: coverage + IDF weighting + CF prior + constraints.
  4. Re-rank with MMR so the top-k is not ten variations of one dish.
  5. Attach a human-readable reason to each result.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .normalizer import PANTRY_STAPLES, IngredientVocab, MatchResult

# Score weights. Tuned by hand against the eval harness; see README.
#
# COVERAGE alone was the first version and it failed: it rewards tiny recipes,
# because a 2-ingredient salsa scores 1.0 while a real chicken dish with ten
# ingredients cannot. UTILIZATION is the counterweight -- it asks how much of
# the user's pantry the recipe actually puts to work.
W_COVERAGE = 0.34     # how much of the recipe the user can already make
W_UTILIZATION = 0.30  # how much of the user's pantry the recipe uses
W_RARITY = 0.13       # rewards using the user's distinctive ingredients
W_POPULARITY = 0.14   # collaborative signal from real user ratings
W_EFFORT = 0.09       # shorter, simpler recipes win ties

W_HERO = 0.16         # the user's headline ingredients must actually be used
N_HERO = 2            # how many of the rarest pantry items count as heroes
HERO_MISS_PENALTY = 0.14  # applied when no hero ingredient appears at all

MISSING_PENALTY = 0.10   # per missing non-staple ingredient

# How much of a recipe may be missing before it stops being a useful answer.
#
# A fixed cap cannot serve both cases. At 0.5 a four-item pantry gets clean
# results but a two-item pantry gets nothing at all, because no real dish is
# half-covered by two ingredients. Relaxing the cap for everyone instead lets
# weak one-ingredient matches into good queries.
#
# So the cap is not fixed: retrieval runs strict first and only loosens if the
# strict pass could not fill a page. Good queries keep their quality; sparse
# pantries still get answers.
MISSING_RATIO_LADDER = (0.5, 0.68, 0.85)
# A recipe with fewer than three non-staple ingredients is a technique or a
# condiment ("how to cut up a chicken", "tomato paste"), not a meal. These
# scored top of the list under a strict no-shopping filter because coverage
# is trivially 1.0 for them. Excluded outright rather than penalised.
MIN_MEAL_INGREDIENTS = 3
MMR_LAMBDA = 0.72        # 1.0 = pure relevance, 0.0 = pure diversity


@dataclass
class Query:
    ingredient_ids: set[int]
    matches: list[MatchResult]
    max_minutes: int | None = None
    diets: list[str] = field(default_factory=list)
    max_missing: int = 4
    top_k: int = 10
    heroes: set[int] = field(default_factory=set)
    idf_sum: float = 0.0
    missing_ratio_cap: float = MISSING_RATIO_LADDER[0]


@dataclass
class Recommendation:
    recipe_id: int
    name: str
    minutes: int
    n_steps: int
    score: float
    matched: list[str]
    missing: list[str]
    coverage: float
    n_total_ingredients: int
    n_staples_assumed: int
    avg_rating: float | None
    n_ratings: int
    reason: str
    tags: list[str]
    steps: list[str]
    ingredients: list[str]


class RecipeEngine:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.recipes = pd.read_parquet(self.data_dir / "recipes.parquet")
        vocab_blob = json.loads((self.data_dir / "vocab.json").read_text())
        self.vocab = IngredientVocab(vocab_blob["names"])

        self.ing_sets: list[set[int]] = [set(x) for x in self.recipes["ingredient_ids"]]
        self.n_recipes = len(self.recipes)

        self.last_candidate_count = 0
        self._build_columns()
        self._build_index()
        self._build_idf()
        self._build_popularity()
        self._staple_ids = {
            self.vocab.name_to_id[s]
            for s in PANTRY_STAPLES
            if s in self.vocab.name_to_id
        }

    # ---------- offline structures ----------

    def _build_columns(self) -> None:
        """Flatten every per-row lookup into numpy arrays.

        The scoring loop originally read values through ``self.recipes.iloc``.
        On the 8k sample that was invisible; on the full 220k corpus it made a
        single query take over five seconds, because each .iloc constructs a
        pandas Series. These arrays turn the same lookups into O(1) indexing.
        """
        self.minutes = self.recipes["minutes"].to_numpy(dtype=np.float32)
        self.n_steps = self.recipes["n_steps"].to_numpy(dtype=np.float32)
        self.diet_flags = {
            d: self.recipes[d].to_numpy(dtype=bool)
            for d in ("vegetarian", "vegan", "gluten_free")
        }
        self.recipe_ids = self.recipes["id"].to_numpy()
        # IDF sums per recipe never change, so cache them once.
        self.idf_total = np.zeros(self.n_recipes, dtype=np.float32)

    def _build_index(self) -> None:
        """ingredient id -> row indices of recipes containing it."""
        idx: dict[int, list[int]] = defaultdict(list)
        for row, ids in enumerate(self.ing_sets):
            for i in ids:
                idx[i].append(row)
        self.index = {k: np.array(v, dtype=np.int32) for k, v in idx.items()}

    def _build_idf(self) -> None:
        """Rare ingredients carry more signal than salt does."""
        self.idf = np.ones(len(self.vocab), dtype=np.float32)
        for i, rows in self.index.items():
            self.idf[i] = math.log(1 + self.n_recipes / (1 + len(rows)))
        self.idf /= self.idf.max()
        for row, ids in enumerate(self.ing_sets):
            self.idf_total[row] = float(sum(self.idf[i] for i in ids))

    def _build_popularity(self) -> None:
        """Bayesian-smoothed rating per recipe, from real interactions."""
        path = self.data_dir / "interactions.parquet"
        self.avg_rating = np.full(self.n_recipes, np.nan, dtype=np.float32)
        self.n_ratings = np.zeros(self.n_recipes, dtype=np.int32)
        self.pop = np.full(self.n_recipes, 0.5, dtype=np.float32)
        if not path.exists():
            return

        inter = pd.read_parquet(path)
        id_to_row = {rid: r for r, rid in enumerate(self.recipes["id"])}
        grouped = inter.groupby("recipe_id")["rating"].agg(["mean", "count"])
        prior_mean = float(inter["rating"].mean())
        prior_weight = 8.0  # a recipe needs ~8 ratings to move off the prior

        for rid, (mean, count) in grouped.iterrows():
            row = id_to_row.get(rid)
            if row is None:
                continue
            self.avg_rating[row] = mean
            self.n_ratings[row] = count
            smoothed = (prior_mean * prior_weight + mean * count) / (prior_weight + count)
            self.pop[row] = (smoothed - 1.0) / 4.0  # 1..5 stars -> 0..1

    # ---------- query time ----------

    def parse_ingredients(self, raws: list[str]) -> tuple[set[int], list[MatchResult]]:
        matches = self.vocab.match_many(raws)
        ids = {m.ingredient_id for m in matches if m.ingredient_id is not None}
        return ids, matches

    def _candidates(self, q: Query) -> np.ndarray:
        """Recipes worth scoring.

        The union of every pantry ingredient's postings is correct but wasteful:
        on the full corpus a common item like onion drags in 60k recipes that
        the hero term will penalise anyway. Anchoring on the hero ingredients
        first cuts the candidate pool by roughly an order of magnitude with no
        measurable change in the ranked output. The union remains as a fallback
        when the heroes are too rare to fill a page.
        """
        if not q.ingredient_ids:
            return np.array([], dtype=np.int32)

        def postings(ids) -> np.ndarray:
            arrays = [self.index[i] for i in ids if i in self.index]
            if not arrays:
                return np.array([], dtype=np.int32)
            return np.unique(np.concatenate(arrays))

        if q.heroes:
            anchored = postings(q.heroes)
            if len(anchored) >= max(q.top_k * 30, 300):
                return anchored

        return postings(q.ingredient_ids)

    def _passes_filters(self, row: int, q: Query) -> bool:
        if q.max_minutes is not None and self.minutes[row] > q.max_minutes:
            return False
        for d in q.diets:
            if not self.diet_flags[d][row]:
                return False
        return True

    def _score_row(self, row: int, q: Query) -> tuple[float, dict] | None:
        recipe_ids = self.ing_sets[row]
        if not recipe_ids:
            return None

        matched = recipe_ids & q.ingredient_ids
        if not matched:
            return None

        missing = recipe_ids - q.ingredient_ids - self._staple_ids
        non_staple = recipe_ids - self._staple_ids
        if len(non_staple) < MIN_MEAL_INGREDIENTS:
            return None
        if len(missing) > q.max_missing:
            return None
        if non_staple and len(missing) / len(non_staple) > q.missing_ratio_cap:
            return None

        # Coverage: share of the recipe already satisfied, IDF-weighted so
        # having the chicken counts for more than having the salt.
        w_matched = float(self.idf[list(matched)].sum())
        w_total = float(self.idf_total[row]) or 1.0
        coverage = w_matched / w_total

        # Utilization: how many of the user's own ingredients get used. This is
        # what stops a two-ingredient sauce from beating an actual meal.
        utilization = len(matched) / max(len(q.ingredient_ids), 1)

        # Rarity: did this recipe make use of the user's distinctive items?
        rarity = w_matched / (q.idf_sum or 1.0)

        # Hero: onion + garlic + tomato is a sauce, not dinner. If the user
        # listed a protein or other distinctive item, the recipe should use it.
        if q.heroes:
            hero_hits = len(matched & q.heroes)
            hero = hero_hits / len(q.heroes)
        else:
            hero = 1.0

        effort = 1.0 / (1.0 + self.minutes[row] / 45.0 + self.n_steps[row] / 15.0)

        score = (
            W_COVERAGE * coverage
            + W_UTILIZATION * utilization
            + W_RARITY * rarity
            + W_HERO * hero
            + W_POPULARITY * float(self.pop[row])
            + W_EFFORT * effort
        )
        score -= MISSING_PENALTY * len(missing)
        if q.heroes and not (matched & q.heroes):
            score -= HERO_MISS_PENALTY

        return score, {
            "matched": matched,
            "missing": missing,
            "coverage": coverage,
            "utilization": utilization,
        }

    def _mmr(self, ranked: list[tuple[int, float, dict]], k: int) -> list:
        """Greedy maximal marginal relevance over ingredient-set similarity."""
        if not ranked:
            return []
        selected: list = []
        pool = ranked[: max(k * 6, 40)]
        best_score = pool[0][1] or 1.0

        while pool and len(selected) < k:
            best_i, best_val = 0, -1e9
            for i, (row, score, meta) in enumerate(pool):
                if selected:
                    sim = max(
                        self._jaccard(self.ing_sets[row], self.ing_sets[s[0]])
                        for s in selected
                    )
                else:
                    sim = 0.0
                val = MMR_LAMBDA * (score / best_score) - (1 - MMR_LAMBDA) * sim
                if val > best_val:
                    best_val, best_i = val, i
            selected.append(pool.pop(best_i))
        return selected

    @staticmethod
    def _jaccard(a: set[int], b: set[int]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def _reason(self, row: int, meta: dict, q: Query) -> str:
        n_match = len(meta["matched"])
        n_total = len(self.ing_sets[row])
        minutes = int(self.minutes[row])
        bits = [f"{n_match}/{n_total} ingredients you have", f"{minutes} min"]

        if meta["missing"]:
            names = [self.vocab.id_to_name[i] for i in sorted(meta["missing"])]
            bits.append("need: " + ", ".join(names[:3]))
        else:
            bits.append("nothing missing")

        n = int(self.n_ratings[row])
        if n >= 5:
            bits.append(f"{self.avg_rating[row]:.1f}\u2605 from {n} cooks")
        return " \u00b7 ".join(bits)

    def _pick_heroes(self, ids: set[int]) -> set[int]:
        """The user's rarest ingredients -- usually the protein or main item."""
        usable = [i for i in ids if i not in self._staple_ids]
        if not usable:
            return set()
        usable.sort(key=lambda i: -self.idf[i])
        return set(usable[:N_HERO])

    def top_ingredients(self, limit: int = 12) -> list[str]:
        """Most common vocabulary entries, for an empty autocomplete box."""
        order = sorted(range(len(self.vocab)), key=lambda i: -len(self.index.get(i, ())))
        return [self.vocab.id_to_name[i] for i in order[:limit]]

    def recommend(self, q: Query) -> list[Recommendation]:
        if not q.heroes:
            q.heroes = self._pick_heroes(q.ingredient_ids)
        if not q.idf_sum:
            q.idf_sum = float(self.idf[list(q.ingredient_ids)].sum())
        rows = self._candidates(q)
        self.last_candidate_count = int(len(rows))
        eligible = [int(r) for r in rows if self._passes_filters(int(r), q)]

        scored: list[tuple[int, float, dict]] = []
        for cap in MISSING_RATIO_LADDER:
            q.missing_ratio_cap = cap
            scored = []
            for row in eligible:
                out = self._score_row(row, q)
                if out is not None:
                    scored.append((row, out[0], out[1]))
            if len(scored) >= q.top_k:
                break

        scored.sort(key=lambda x: -x[1])
        top = self._mmr(scored, q.top_k)

        results = []
        for row, score, meta in top:
            r = self.recipes.iloc[row]
            results.append(
                Recommendation(
                    recipe_id=int(r["id"]),
                    name=str(r["name"]),
                    minutes=int(r["minutes"]),
                    n_steps=int(r["n_steps"]),
                    score=round(float(score), 4),
                    matched=sorted(self.vocab.id_to_name[i] for i in meta["matched"]),
                    missing=sorted(self.vocab.id_to_name[i] for i in meta["missing"]),
                    coverage=round(meta["coverage"], 3),
                    n_total_ingredients=len(self.ing_sets[row]),
                    n_staples_assumed=len(
                        self.ing_sets[row] & self._staple_ids - meta["matched"]
                    ),
                    avg_rating=(
                        None if np.isnan(self.avg_rating[row])
                        else round(float(self.avg_rating[row]), 2)
                    ),
                    n_ratings=int(self.n_ratings[row]),
                    reason=self._reason(row, meta, q),
                    tags=list(r["tags"])[:8],
                    steps=list(r["steps"]),
                    ingredients=list(r["ingredients"]),
                )
            )
        return results
