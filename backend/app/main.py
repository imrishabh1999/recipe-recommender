"""HTTP API for the recipe recommender.

Three endpoints:
  GET  /api/health       readiness + corpus stats
  GET  /api/ingredients  autocomplete over the canonical vocabulary
  POST /api/recommend    the actual recommendation call
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import Query, RecipeEngine

DATA_DIR = Path(os.getenv("DATA_DIR", "data/processed"))
STATIC_DIR = Path(os.getenv("STATIC_DIR", "static"))

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loading the corpus takes a moment, so it happens once at boot rather
    # than on the first request.
    t0 = time.perf_counter()
    state["engine"] = RecipeEngine(DATA_DIR)
    state["load_seconds"] = round(time.perf_counter() - t0, 2)
    yield
    state.clear()


app = FastAPI(
    title="Cook What You Have",
    description="Pantry-first recipe recommendations with explanations.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- schemas ----------


class RecommendRequest(BaseModel):
    ingredients: list[str] = Field(..., min_length=1, max_length=30)
    max_minutes: int | None = Field(default=None, ge=5, le=300)
    diets: list[Literal["vegetarian", "vegan", "gluten_free"]] = []
    max_missing: int = Field(default=4, ge=0, le=8)
    top_k: int = Field(default=10, ge=1, le=30)


class IngredientMatch(BaseModel):
    raw: str
    canonical: str | None
    method: str
    score: float


class RecipeOut(BaseModel):
    recipe_id: int
    name: str
    minutes: int
    n_steps: int
    score: float
    coverage: float
    n_total_ingredients: int
    n_staples_assumed: int
    matched: list[str]
    missing: list[str]
    avg_rating: float | None
    n_ratings: int
    reason: str
    tags: list[str]
    steps: list[str]
    ingredients: list[str]
    source: str = "food.com"


class RecommendResponse(BaseModel):
    results: list[RecipeOut]
    matches: list[IngredientMatch]
    unmatched: list[str]
    heroes: list[str]
    latency_ms: float
    candidates_considered: int


# ---------- endpoints ----------


@app.get("/api/health")
def health() -> dict:
    engine: RecipeEngine = state["engine"]
    return {
        "status": "ok",
        "recipes": engine.n_recipes,
        "vocabulary": len(engine.vocab),
        "load_seconds": state.get("load_seconds"),
    }


@app.get("/api/ingredients")
def ingredients(q: str = "", limit: int = 12) -> list[str]:
    """Prefix-first autocomplete. Steering users onto known vocabulary is a
    cheaper fix than correcting bad input after the fact."""
    engine: RecipeEngine = state["engine"]
    query = q.strip().lower()
    if not query:
        return engine.top_ingredients(limit)
    starts = [n for n in engine.vocab.names if n.startswith(query)]
    contains = [n for n in engine.vocab.names if query in n and not n.startswith(query)]
    ordered = sorted(starts, key=len) + sorted(contains, key=len)
    return ordered[:limit]


@app.post("/api/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest) -> RecommendResponse:
    engine: RecipeEngine = state["engine"]
    t0 = time.perf_counter()

    cleaned = [i.strip() for i in req.ingredients if i and i.strip()]
    if not cleaned:
        raise HTTPException(status_code=422, detail="No usable ingredients supplied.")

    ids, matches = engine.parse_ingredients(cleaned)
    unmatched = [m.raw for m in matches if m.ingredient_id is None]

    if not ids:
        # Every ingredient failed to match. Say so plainly rather than
        # returning an empty list that looks like a server error.
        return RecommendResponse(
            results=[],
            matches=[IngredientMatch(**m.__dict__) for m in matches],
            unmatched=unmatched,
            heroes=[],
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            candidates_considered=0,
        )

    query = Query(
        ingredient_ids=ids,
        matches=matches,
        max_minutes=req.max_minutes,
        diets=list(req.diets),
        max_missing=req.max_missing,
        top_k=req.top_k,
    )
    results = engine.recommend(query)

    return RecommendResponse(
        results=[RecipeOut(**r.__dict__) for r in results],
        matches=[IngredientMatch(**m.__dict__) for m in matches],
        unmatched=unmatched,
        heroes=sorted(engine.vocab.id_to_name[i] for i in query.heroes),
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        candidates_considered=engine.last_candidate_count,
    )


# ---------- static frontend ----------

if STATIC_DIR.exists():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str) -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")
