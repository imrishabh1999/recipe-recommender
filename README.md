# Cook What You Have

A recipe recommender that starts from the wrong end of the problem.

Most recipe apps ask what you want to eat and then hand you a shopping list.
This one asks what is already in your kitchen and ranks recipes by how much of
them you can cook right now. Every result explains itself: which of your
ingredients it uses, what is still missing, and why it ranked where it did.

- **Live demo:** https://recipe-recommender-7qvf.onrender.com
- **Repository:** https://github.com/imrishabh1999/recipe-recommender

> The demo runs on Render's free tier, which sleeps after 15 minutes of
> inactivity. The first request may take up to 50 seconds while the container
> wakes; everything after that responds in well under a second.

---

## 1. Problem statement

Recommendation systems for food normally optimise for taste preference. That
assumes an unconstrained pantry — you decide you want risotto, then you buy
arborio rice. The common real situation is the reverse: it is 8pm, there is
chicken, some rice, half an onion and a tub of yogurt, and the question is
what those four things can become.

That reframing changes the problem in three ways:

1. **The query is a set, not a history.** There is no user ID, no watch
   history, no prior ratings to personalise from. The entire signal is a
   handful of ingredient strings typed by a stranger.
2. **Constraints are hard, not soft.** A recipe requiring an ingredient the
   user does not have is not merely a worse suggestion; past a threshold it is
   the wrong answer.
3. **Explanations are load-bearing.** "You have 4 of these 6 things" is
   directly actionable in a way that "87% match" is not.

## 2. Use case and motivation

The target user is someone cooking at home who wants to use what they already
have — to waste less, shop less, or just decide faster. The interface is built
for the moment of standing in front of an open fridge.

## 3. Dataset

**[Food.com Recipes and Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)**
(Kaggle, ~230k recipes and 1.1M user reviews scraped from Food.com).

| File | Used for |
|---|---|
| `RAW_recipes.csv` | recipe name, ingredients, steps, tags, minutes, nutrition |
| `RAW_interactions.csv` | user ratings, used for the popularity prior and CF baseline |

After cleaning, **220,327 recipes** and **1,011,859 ratings** from **187,719
users** survive into the index.

### Why this dataset

It is the only large public corpus with all three of: structured ingredient
lists (not free-text paragraphs), real user ratings, and step-by-step methods.
The ingredient lists are what make a pantry query possible at all; the ratings
are what make a collaborative signal possible; the steps are what make the
result useful once you have chosen something.

### The curated supplement

Food.com is US-centric. An Indian pantry query — `paneer, tamatar, pyaz,
adrak` — returned "toast pizza" and "taco in a bag" in early testing. The
ingredient normalisation was working correctly; the corpus simply had nothing
relevant.

Rather than document that as an unavoidable limitation,
`backend/data/raw/indian_recipes.json` adds **60 hand-written Indian recipes**
with the same schema, merged through the same pipeline. This is a deliberate
trade: those recipes have **no interaction history**, so the collaborative and
popularity components of the score are neutral for them and only the content
signal applies. That is the real limitation, and it is narrower and more
honest than "no Indian food".

## 4. Approach

A hybrid, retrieval-then-rank pipeline. Five stages:

```
pantry input
    |  normalise strings to canonical ingredient IDs
candidate retrieval        inverted index, anchored on hero ingredients
    |
hybrid scoring             coverage + utilisation + rarity + hero
    |                      + popularity + effort
MMR re-ranking             trade relevance against intra-list similarity
    |
explained results
```

### 4.1 Ingredient normalisation

The hardest part of this system is not ranking, it is that the user types
`2 large tomato` and the dataset says `fresh roma tomatoes`.

A five-step cascade, each stage running only if the previous one failed:

| Stage | Example |
|---|---|
| Clean | strip quantities, units, prep words: `freshly chopped basil leaves` → `basil` |
| Singularise | `tomatoes` → `tomato`, with an irregular-plural table |
| Unit-noun strip | `garlic cloves` → `garlic` (but `bay leaf` is protected) |
| Alias map | ~130 entries: `capsicum` → `bell pepper`, `dal` → `lentil`, `haldi` → `turmeric` |
| Fuzzy match | Levenshtein against the canonical vocabulary, cutoff 86 |

The alias table covers Indian and British English deliberately: a US recipe
corpus has no idea what `bhindi`, `besan` or `courgette` are.

The canonical vocabulary (**7,202 ingredients**) is derived from the corpus
itself — every ingredient mention is normalised, then anything appearing in
fewer than 3 recipes is pruned as a typo or one-off brand name.

### 4.2 Retrieval

An inverted index maps each ingredient ID to the rows containing it. Candidate
generation anchors on the **hero ingredients** — the two rarest non-staple
items in the pantry, by IDF — and falls back to the full union when the heroes
are too rare to fill a page.

Anchoring matters at scale. The union of every pantry ingredient's postings
pulls in 60k+ recipes on a query containing onion, and the hero term penalises
most of them anyway.

### 4.3 Scoring

```
score = 0.34 * coverage      IDF-weighted share of the recipe you can supply
      + 0.30 * utilisation   share of your pantry the recipe puts to work
      + 0.16 * hero          does it use your headline ingredients
      + 0.13 * rarity        does it use your distinctive items, not just staples
      + 0.14 * popularity    Bayesian-smoothed rating, prior weight 8
      + 0.09 * effort        shorter and simpler wins ties
      - 0.10 * per missing non-staple ingredient
      - 0.14 * if no hero ingredient appears at all
```

Weights were tuned by hand against the evaluation harness in section 7.

### 4.4 Diversity

Greedy **maximal marginal relevance** over ingredient-set Jaccard similarity,
lambda = 0.72. Without it the top ten collapses into ten variations of one
dish.

### 4.5 Explanation

Rule-based, not LLM-generated:

> `4/13 ingredients you have · 35 min · need: cream, garlic · 4.6 stars from 22 cooks`

An LLM layer was considered and rejected. The explanation is derived
deterministically from the same numbers that produced the ranking, so it
cannot drift from the actual reason. It also costs no latency and no API key,
and it is reproducible for an evaluator running the system offline.

## 5. System architecture

```
+-------------------------------------------------+
|  React SPA (Vite)                               |
|  pantry chips - autocomplete - filters - cards  |
+-------------------+-----------------------------+
                    |  /api/*  (same origin)
+-------------------v-----------------------------+
|  FastAPI                                        |
|  /api/health  /api/ingredients  /api/recommend  |
|                                                 |
|  RecipeEngine  (loaded once at startup)         |
|   inverted index - IDF - popularity prior       |
|   scoring - MMR - explanation                   |
+-------------------+-----------------------------+
                    |  read at boot
+-------------------v-----------------------------+
|  Prebuilt artifacts                             |
|  recipes.parquet - interactions.parquet         |
|  vocab.json                                     |
+-------------------------------------------------+
        ^
        |  offline, run once
   data_prep.py  <-  RAW_recipes.csv, RAW_interactions.csv,
                     indian_recipes.json
```

Two processes in development (Vite on 5173, FastAPI on 8000); one container in
production, where FastAPI serves the built bundle so evaluators get a single
URL.

## 6. Technologies

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI + Pydantic | typed request/response, free OpenAPI docs |
| Engine | NumPy + pandas | index and scoring in-process, no external service |
| Matching | rapidfuzz | fast Levenshtein over a 7k vocabulary |
| Storage | Parquet | columnar, compressed, loads in ~2s |
| UI | React + Vite | no framework beyond what the interaction needs |
| Deploy | Docker on Render | free tier, single URL, container stays warm while in use |

No vector database, no embedding model, no LLM. Each was considered; none
earned its complexity for a query that is fundamentally a weighted set
intersection.

## 7. Evaluation

### Methodology

There is no logged dataset of "user typed a pantry, then cooked X", so the
test set is derived from real interactions:

1. Take users who rated at least two recipes 4 stars or above.
2. Hold out one such recipe as the **target**.
3. Build a synthetic pantry from that recipe's non-staple ingredients,
   **dropping 35%** so the task is not trivially solvable.
4. Ask each system for 10 recipes; check whether the target comes back, and
   how high.

This understates absolute quality — a recipe the user never rated may be an
excellent recommendation and is scored as a miss — but it is identical across
systems, which is what a baseline comparison needs.

### Results

300 held-out cases, 220,327 recipes, k = 10:

| System | Recall@10 | NDCG@10 | Coverage | Diversity | p50 | p95 |
|---|---|---|---|---|---|---|
| popularity | 0.020 | 0.010 | 0.000 | 0.935 | 0 ms | 0 ms |
| content-only | 0.287 | 0.179 | 0.008 | 0.710 | 163 ms | 304 ms |
| collaborative | 0.000 | 0.000 | 0.008 | 0.935 | 176 ms | 325 ms |
| **hybrid (deployed)** | **0.837** | **0.718** | **0.012** | 0.722 | 589 ms | 1171 ms |

Reproduce with:

```bash
python eval/evaluate.py --data data/processed --cases 300
```

### Reading the table

**The hybrid nearly triples content-only recall** (0.837 vs 0.287) and
quadruples NDCG. The NDCG gap is the more meaningful one: it means the hybrid
does not merely find the right recipe, it puts it near the top.

**Collaborative filtering scores zero, and that is the expected result.** CF
needs a user history to reason from. This system has none — the entire query
is a pantry from an anonymous visitor. Seeding CF from ingredient-matched
recipes inherits all of the content signal's weakness and adds noise on top.
This is the empirical justification for making the system content-first and
using the collaborative signal only as a 0.14-weight tie-breaker.

**Content-only degrades badly with scale.** On an 8k-recipe sample it reached
0.79 recall; on the full 220k corpus it drops to 0.29. Ingredient overlap
alone stops discriminating once there are thirty thousand recipes containing
onion. The hybrid holds at 0.84 across both. This is the strongest argument
for the added complexity.

**Diversity is a genuine trade-off, not a win.** Popularity and CF score
higher (0.935) simply because they return unrelated recipes. MMR pulls the
hybrid to 0.722, slightly above pure content matching, but relevance-first
scoring inherently surfaces similar dishes. This is a deliberate choice, not
an oversight.

**Coverage is low across the board** (~1% of catalogue). With 220k recipes and
10 results per query, 300 queries can touch at most 3,000 recipes. The
relative ordering is what matters: the hybrid explores 50% more of the
catalogue than content-only.

## 8. Test cases

### Successful scenarios

| Input | Top results | What it shows |
|---|---|---|
| `paneer, tamatar, pyaz, adrak` | matar paneer, palak paneer, paneer butter masala | Hindi aliases resolve; curated supplement surfaces |
| `chicken, rice, yogurt, onion, garlic` | chicken biryani, tandoori chicken | heroes = chicken + rice; marinade-shaped dishes rank correctly |
| `flour, sugar, butter, egg, vanilla extract` | cakes, cookies, quick breads | clean domain separation with no explicit category model |
| `chickpea, onion, tomato, ginger, garlic` | chana masala | correct dish from a five-ingredient pantry |
| any pantry, **shopping allowed = 0** | only fully-cookable recipes | hard constraint honoured, result count drops visibly |

### Failure scenarios

**1. Ingredients outside the vocabulary.** `kohlrabi` in a small corpus, or any
misspelling beyond fuzzy range, is dropped. The UI reports this explicitly
rather than silently ignoring it — a silent drop makes the system look stupid,
a stated one makes it look honest.

**2. Regional coverage beyond the supplement.** The 60 curated recipes cover
common North and South Indian home cooking. A pantry aimed at, say, Kerala
seafood or North-Eastern cuisine falls back to the US corpus and degrades.

**3. Rating bias.** 72% of Food.com ratings are 5 stars. The popularity prior
is therefore weakly discriminative, which is part of why its weight is only
0.14.

**4. No true personalisation.** Two users with identical pantries get identical
results. The system has no notion of who is asking.

**5. Over-constrained queries return nothing.** A three-ingredient pantry with
a 15-minute cap, a vegan filter and zero shopping allowed is often empty. The
empty state suggests which constraint to relax, but the system cannot
gracefully degrade on its own.

**6. Curated recipes carry no ratings.** They can never benefit from the
popularity term, so they compete on content signal alone.

## 9. Key design decisions

Each of these came out of a specific failure observed during development.

**Coverage alone rewards trivial recipes.** The first scoring function used
IDF-weighted coverage only. A two-ingredient salsa scored 1.0 and beat every
real chicken dish, because a ten-ingredient recipe can never reach high
coverage from a five-item pantry. Fixed by adding **utilisation** — the share
of the *user's* pantry the recipe uses.

**Utilisation alone still ignores the protein.** With both terms, `chicken,
rice, onion, garlic, tomato` still returned garlic salsa: it used three of the
five pantry items, just not the two that matter. Fixed by adding the **hero
term** — the two rarest non-staple pantry items, by IDF, must appear.

**Spices are not missing ingredients.** With hero scoring in place, every
Indian dish was still filtered out: paneer butter masala listed eight
"missing" ingredients, of which six were turmeric, cumin, garam masala and
similar. Treating spices as **pantry staples** alongside salt and oil fixed
this in one change. This is an assumption about kitchens, and it is stated as
one.

**Technique pages are not recipes.** Under a strict no-shopping filter the top
results became "How To Cut Up A Chicken" and "Tomato Paste" — one-ingredient
entries with trivially perfect coverage. Recipes with fewer than three
non-staple ingredients are now **excluded outright**, not penalised.

**A fixed constraint threshold cannot serve every pantry.** Recipes where more
than half the non-staple ingredients were missing were dropped outright. That
gave clean results for a four-item pantry and *zero* results for a two-item
one, since no real dish is half-covered by two ingredients. Relaxing the cap
globally let weak one-ingredient matches into the good queries instead.
Retrieval now runs the strict cap first and only loosens it if the strict pass
could not fill a page — quality where quality is available, answers everywhere
else.

**Readiness drives the visual design, not decoration.** Each result card is
colour-coded by how many ingredients are still needed: green means cook it
now, amber means one shop away. A page of twelve results reads as a gradient
rather than a uniform wall of text, and the colour carries the same
information the ranking does.

**Fuzzy matching must not be substring-based.** rapidfuzz's default `WRatio`
scored `dal` against `vidalia onion` above the cutoff, because the substring
is present. The system returned a confidently wrong hero ingredient rather
than an error. Switched to plain Levenshtein `ratio` plus a length guard.

**pandas `.iloc` in a hot loop is a scaling trap.** On the 8k sample a query
took 200 ms and the per-row `self.recipes.iloc[row]["minutes"]` lookups were
invisible. On 220k recipes the same query took **5,431 ms**, because each
`.iloc` constructs a pandas Series and the loop ran roughly 60,000 times.
Flattening every per-row lookup into NumPy arrays cut it to ~150 ms.

**One container, not two services.** The Dockerfile builds the React bundle
with Node, then serves it from the same FastAPI process. Evaluators get one
URL and there is no CORS configuration to get wrong.

## 10. Assumptions

- **Staples are always available.** Salt, water, oil, sugar, and ~35 common
  spices are assumed present. Without this every result reports "missing:
  salt" and scoring becomes meaningless.
- **Ingredient identity survives normalisation.** `garlic cloves` and `garlic`
  are treated as one ingredient. This is right far more often than it is
  wrong, but it does lose genuine distinctions (`green chile` and `red chile`
  are kept separate; `roma tomato` and `tomato` are not merged).
- **A 4-star-or-better rating means the recipe was a good recommendation** for
  that user. This underpins the entire evaluation protocol.
- **Users type ingredients, not dishes.** There is no intent classifier; a
  query of "biryani" is matched as an ingredient and will fail.

## 11. Known limitations

- No personalisation or user accounts.
- No nutritional or allergen filtering beyond the three diet tags carried in
  the source data, and those tags are self-reported by recipe authors.
- Diet filters are only as reliable as those tags — a recipe untagged
  `vegetarian` is excluded even if it happens to be vegetarian.
- Scoring weights are hand-tuned, not learned. With interaction data over
  pantry queries they could be fitted properly.
- The deployed build uses a 20k-recipe subset (all curated recipes plus the
  most-rated Food.com entries) to fit a 512 MB free-tier instance; the full
  220k corpus runs locally and is what the evaluation in section 7 measures.
- Single-process, in-memory index. Fine to roughly a few hundred concurrent
  users; beyond that the index belongs in a shared service.
- The free-tier instance sleeps after 15 minutes idle, so the first request
  after a quiet period pays a cold-start cost the engine itself does not.

## 12. Future improvements

**Next, with a day:** substitution suggestions ("no cream — use milk plus
butter"), since the missing-ingredient list already computes exactly what
would need replacing.

**With a week:** learn the scoring weights from click data instead of
hand-tuning them, and add a proper cold-start-aware CF model over
ingredient-cluster co-occurrence rather than raw recipe co-rating.

**With a month:** a two-tower retrieval model embedding pantries and recipes
into a shared space, evaluated against this same harness — the baseline table
in section 7 is exactly the artefact needed to justify or reject that
complexity.

## 13. Comparison with existing products

The closest commercial analogues are **SuperCook** (pantry-first) and
**Yummly** (preference-first).

**Similarities.** Like SuperCook, the input is a pantry and results are ranked
by what you can make now. Like Yummly, there are diet and time filters and
recipes carry ratings.

**Differences.** SuperCook shows a binary makeable / not-makeable split with
no ranking beyond that, and no explanation of ordering. Yummly ranks by
learned taste preference and treats missing ingredients as a shopping list
rather than a penalty. This system ranks continuously and shows the ranking
rationale on every card — the match meter is the explanation, not a decoration
next to it.

**Current limitations against them.** No personalisation, a far smaller
corpus, no images, no shopping-list integration, no mobile app.

**What I would build next to close the gap.** Ingredient substitution first,
then optional accounts so that a returning user's cooking history can feed the
collaborative term the current evaluation shows is dormant.

---

## Running locally

Requires Python 3.11+ and Node 20+.

```bash
git clone <your-repo-url>
cd recipe-recommender
```

**1. Get the data.** Download the
[Food.com dataset](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)
and place `RAW_recipes.csv` and `RAW_interactions.csv` in `backend/data/raw/`.
The pipeline falls back to `sample_recipes.csv` / `sample_interactions.csv` if
the full files are absent.

**2. Backend.**

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

python -m app.data_prep data/raw data/processed
uvicorn app.main:app --reload --port 8000
```

**3. Frontend**, in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The API docs are at http://localhost:8000/docs.

## Running the evaluation

```bash
cd backend
python eval/evaluate.py --data data/processed --cases 300
```

Writes `eval_report.json` and `eval_report.md`.

## Deployment

The Dockerfile builds the React bundle with Node, then serves it from the same
FastAPI process, so the deployment is a single container on a single URL.

```bash
# build a corpus sized for the target instance
python -m app.data_prep data/raw data/processed --limit=20000

docker build -t cook-what-you-have .
docker run -p 7860:7860 cook-what-you-have
```

Deployed on **Render** as a Docker web service pointed at this repository.
`PORT` is supplied by the platform and read by the container's start command,
so no configuration is needed beyond selecting Docker as the runtime.

`data/processed/` is committed rather than gitignored, because the image needs
the prebuilt artifacts at build time — the raw Kaggle CSVs are 900 MB and
cannot live in the repository.

### Sizing the corpus

The engine holds its index in memory, which sets a hard relationship between
corpus size and the instance you need:

| Recipes | Resident memory |
|---|---|
| 15,000 | ~320 MB |
| 20,000 | ~400 MB |
| 60,000 | ~990 MB |
| 220,327 (full) | ~2 GB |

The live demo runs 20,000 recipes to fit a 512 MB instance: all 60 curated
recipes plus the most-rated Food.com entries, which retains 75% of the rating
signal from 9% of the catalogue. The full corpus runs locally.

## Project layout

```
backend/
  app/
    normalizer.py    ingredient cleaning, aliases, fuzzy matching
    data_prep.py     CSV to parquet artifacts + vocabulary
    engine.py        index, scoring, MMR, explanations
    main.py          FastAPI endpoints
  eval/
    evaluate.py      four-system baseline comparison
  data/
    raw/             source CSVs + curated Indian recipes
    processed/       generated artifacts (gitignored)
frontend/
  src/
    App.jsx          state and layout
    api.js           API client
    components/      PantryPanel, RecipeCard
Dockerfile           multi-stage: Node build, FastAPI serve
```
