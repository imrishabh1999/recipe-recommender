"""Build model artifacts from the raw Food.com CSVs.

Run once, offline. Produces everything the API needs at startup:
  recipes.parquet     cleaned recipe table with canonical ingredient IDs
  vocab.json          canonical ingredient vocabulary
  interactions.parquet  filtered user ratings for collaborative filtering
"""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from .normalizer import canonicalize

# Recipes outside these bounds are data errors, not real recipes.
MIN_MINUTES = 1
MAX_MINUTES = 300
MIN_INGREDIENTS = 2
MAX_INGREDIENTS = 25

# An ingredient seen fewer times than this cannot support recommendations.
MIN_INGREDIENT_FREQ = 3

DIET_TAGS = {
    "vegetarian": "vegetarian",
    "vegan": "vegan",
    "gluten-free": "gluten_free",
}


def _parse_list(s: str) -> list:
    try:
        v = ast.literal_eval(s)
        return v if isinstance(v, list) else []
    except (ValueError, SyntaxError):
        return []


def _load_supplement(path: Path, start_id: int) -> pd.DataFrame | None:
    """Curated recipes that fill a gap in the source corpus.

    Food.com is US-centric: an Indian pantry query returns almost nothing
    usable. These recipes are hand-written and carry no interaction history,
    so collaborative signal does not apply to them -- see README limitations.
    """
    if not path.exists():
        return None
    items = json.loads(path.read_text())
    rows = []
    for n, it in enumerate(items):
        rows.append({
            "name": it["name"],
            "id": start_id + n,
            "minutes": int(it["minutes"]),
            "tags": list(it.get("tags", [])),
            "nutrition": [],
            "n_steps": len(it["steps"]),
            "steps": list(it["steps"]),
            "description": it.get("description", ""),
            "ingredients": list(it["ingredients"]),
            "n_ingredients": len(it["ingredients"]),
        })
    return pd.DataFrame(rows)


def build(recipes_csv: Path, interactions_csv: Path, out_dir: Path,
          supplement: Path | None = None, max_recipes: int | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict = {}

    df = pd.read_csv(recipes_csv)
    stats["recipes_raw"] = len(df)

    df = df.dropna(subset=["name", "ingredients"])
    df["ingredients"] = df["ingredients"].apply(_parse_list)
    df["tags"] = df["tags"].apply(_parse_list)
    df["steps"] = df["steps"].apply(_parse_list)
    df["nutrition"] = df["nutrition"].apply(_parse_list)
    df["source"] = "food.com"

    if supplement is not None:
        extra = _load_supplement(supplement, start_id=9_000_000)
        if extra is not None:
            extra["source"] = "curated"
            df = pd.concat([df, extra], ignore_index=True)
            stats["supplement_recipes"] = len(extra)

    df = df[
        df["minutes"].between(MIN_MINUTES, MAX_MINUTES)
        & df["ingredients"].str.len().between(MIN_INGREDIENTS, MAX_INGREDIENTS)
    ].copy()
    stats["recipes_after_filter"] = len(df)

    # Canonicalize every ingredient mention, then keep only frequent canonicals.
    df["canonical"] = df["ingredients"].apply(
        lambda lst: [c for c in (canonicalize(x) for x in lst) if c]
    )
    freq = Counter()
    for lst in df["canonical"]:
        freq.update(set(lst))
    stats["canonical_before_prune"] = len(freq)

    vocab_names = sorted(n for n, c in freq.items() if c >= MIN_INGREDIENT_FREQ)
    name_to_id = {n: i for i, n in enumerate(vocab_names)}
    stats["vocab_size"] = len(vocab_names)

    df["ingredient_ids"] = df["canonical"].apply(
        lambda lst: sorted({name_to_id[c] for c in lst if c in name_to_id})
    )
    # A recipe whose ingredients were all pruned cannot be retrieved.
    df = df[df["ingredient_ids"].str.len() >= MIN_INGREDIENTS].copy()
    stats["recipes_final"] = len(df)

    for tag, col in DIET_TAGS.items():
        df[col] = df["tags"].apply(lambda t, tg=tag: tg in t)

    df["calories"] = df["nutrition"].apply(lambda n: n[0] if n else None)
    df["search_text"] = (
        df["name"].fillna("")
        + " . "
        + df["canonical"].apply(lambda lst: ", ".join(lst))
        + " . "
        + df["tags"].apply(lambda t: " ".join(t[:12]))
    )

    keep = [
        "id", "name", "minutes", "n_steps", "n_ingredients", "description",
        "ingredients", "canonical", "ingredient_ids", "tags", "steps",
        "calories", "search_text", "vegetarian", "vegan", "gluten_free", "source",
    ]
    recipes = df[keep].reset_index(drop=True)

    inter = pd.read_csv(interactions_csv)
    inter = inter[inter["recipe_id"].isin(set(recipes["id"]))]
    # rating == 0 means "reviewed without rating", not "rated zero".
    inter = inter[inter["rating"] > 0][["user_id", "recipe_id", "rating"]]
    stats["interactions"] = len(inter)
    stats["users"] = inter["user_id"].nunique()

    if max_recipes and len(recipes) > max_recipes:
        # Deployment build. Rated recipes are the ones the collaborative
        # signal can speak to, and unrated ones are mostly long-tail noise,
        # so ranking by rating count keeps the useful corpus and drops the
        # weight. Curated recipes are always kept -- they have no ratings by
        # construction and are the whole point of the supplement.
        counts = inter.groupby("recipe_id").size()
        recipes = recipes.assign(_n=recipes["id"].map(counts).fillna(0))
        curated = recipes[recipes["source"] == "curated"]
        rest = recipes[recipes["source"] != "curated"].nlargest(
            max_recipes - len(curated), "_n"
        )
        recipes = (
            pd.concat([curated, rest])
            .drop(columns="_n")
            .sort_values("id")
            .reset_index(drop=True)
        )
        inter = inter[inter["recipe_id"].isin(set(recipes["id"]))]
        stats["recipes_deployed"] = len(recipes)
        stats["interactions_deployed"] = len(inter)

    recipes.to_parquet(out_dir / "recipes.parquet", index=False)
    inter.to_parquet(out_dir / "interactions.parquet", index=False)
    (out_dir / "vocab.json").write_text(
        json.dumps(
            {"names": vocab_names, "freq": {n: freq[n] for n in vocab_names}},
            indent=1,
        )
    )
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def _pick(base: Path, full: str, sample: str) -> Path:
    """Prefer the full corpus, fall back to the sample if that is all there is.

    Both are valid inputs. Hardcoding one filename meant the pipeline broke
    depending on which download the user had on disk.
    """
    if (base / full).exists():
        return base / full
    if (base / sample).exists():
        return base / sample
    raise FileNotFoundError(
        f"Need {full} or {sample} in {base}. "
        "Download the Food.com dataset from Kaggle and place the CSVs there."
    )


if __name__ == "__main__":
    import sys

    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/processed")
    limit = None
    for a in sys.argv[3:]:
        if a.startswith("--limit="):
            limit = int(a.split("=", 1)[1])

    recipes = _pick(base, "RAW_recipes.csv", "sample_recipes.csv")
    inter = _pick(base, "RAW_interactions.csv", "sample_interactions.csv")
    print(f"recipes:      {recipes.name}")
    print(f"interactions: {inter.name}")
    if limit:
        print(f"limit:        {limit:,} recipes (deployment build)")
    s = build(recipes, inter, out, supplement=base / "indian_recipes.json",
              max_recipes=limit)
    print(json.dumps(s, indent=2))
