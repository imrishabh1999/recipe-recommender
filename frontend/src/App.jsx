import { useEffect, useState } from "react";
import PantryPanel from "./components/PantryPanel.jsx";
import RecipeCard from "./components/RecipeCard.jsx";
import { getHealth, recommend } from "./api.js";

const EXAMPLES = [
  ["paneer", "tomato", "onion", "ginger"],
  ["chicken", "rice", "yogurt", "onion", "garlic"],
  ["flour", "sugar", "butter", "egg", "vanilla extract"],
  ["chickpea", "onion", "tomato", "garlic"],
];

export default function App() {
  const [items, setItems] = useState([]);
  const [maxMinutes, setMaxMinutes] = useState(240);
  const [maxMissing, setMaxMissing] = useState(3);
  const [diets, setDiets] = useState([]);
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth(null));
  }, []);

  function addItem(name) {
    setItems((prev) => (prev.includes(name) ? prev : [...prev, name]));
  }

  function removeItem(name) {
    setItems((prev) => prev.filter((n) => n !== name));
  }

  function toggleDiet(id) {
    setDiets((prev) => (prev.includes(id) ? prev.filter((d) => d !== id) : [...prev, id]));
  }

  async function run(pantry = items) {
    if (!pantry.length) return;
    setBusy(true);
    setError(null);
    try {
      const payload = {
        ingredients: pantry,
        diets,
        max_missing: maxMissing,
        top_k: 12,
      };
      if (maxMinutes < 240) payload.max_minutes = maxMinutes;
      setData(await recommend(payload));
    } catch (e) {
      setError(e.message);
      setData(null);
    } finally {
      setBusy(false);
    }
  }

  function runExample(list) {
    setItems(list);
    run(list);
  }

  const heroes = data?.heroes ?? [];
  const unmatched = data?.unmatched ?? [];
  const results = data?.results ?? [];

  return (
    <>
      <header className="hero">
        <div className="hero-inner">
          <span className="eyebrow">pantry-first recipes</span>
          <h1 className="wordmark">
            Cook what
            <em>you have</em>
          </h1>
          <p className="hero-sub">
            Tell it what is in the kitchen right now. It ranks recipes by how
            much of them you can already make, and shows exactly why each one
            made the list.
          </p>
          <span className="corpus-pill">
            <i />
            {health ? (
              <>
                <b>{health.recipes.toLocaleString()}</b> recipes ·{" "}
                <b>{health.vocabulary.toLocaleString()}</b> ingredients indexed
              </>
            ) : (
              "connecting to the index…"
            )}
          </span>
        </div>
      </header>

      <div className="shell">
      <div className="layout">
        <PantryPanel
          items={items}
          onAdd={addItem}
          onRemove={removeItem}
          heroes={heroes}
          unmatched={unmatched}
          maxMinutes={maxMinutes}
          setMaxMinutes={setMaxMinutes}
          diets={diets}
          toggleDiet={toggleDiet}
          maxMissing={maxMissing}
          setMaxMissing={setMaxMissing}
          onSubmit={() => run()}
          busy={busy}
        />

        <main>
          <div className="results-head">
            <h2 className="results-title">
              {results.length ? `${results.length} recipes you can make` : "Results"}
            </h2>
            {data && (
              <div className="telemetry">
                <span>{data.latency_ms} ms</span>
                <span>{data.candidates_considered.toLocaleString()} scanned</span>
                {heroes.length > 0 && <span>built around {heroes.join(" + ")}</span>}
              </div>
            )}
          </div>

          {error && (
            <div className="notice">
              {error}. Check that the API is running, then try again.
            </div>
          )}

          {unmatched.length > 0 && (
            <div className="notice">
              Not in the index: {unmatched.map((u) => <code key={u}>{u} </code>)}
              — those were left out of the search.
            </div>
          )}

          {busy && (
            <>
              <div className="skeleton" />
              <div className="skeleton" />
              <div className="skeleton" />
            </>
          )}

          {!busy && results.length > 0 && (
            <ul className="card-list">
              {results.map((r, i) => (
                <RecipeCard key={r.recipe_id} recipe={r} rank={i + 1} />
              ))}
            </ul>
          )}

          {!busy && data && results.length === 0 && (
            <div className="empty">
              <h3>Nothing matched those constraints</h3>
              <p>
                Try allowing an extra shopping item, raising the time limit, or dropping a
                diet filter. Narrow pantries with a hard time cap often come up empty.
              </p>
            </div>
          )}

          {!busy && !data && !error && (
            <div className="empty">
              <h3>Start with what is in the kitchen</h3>
              <p>
                Add a few ingredients on the left. Every result shows which of them it
                uses, what is still missing, and why it ranked where it did.
              </p>
              <div className="example-row">
                {EXAMPLES.map((ex) => (
                  <button key={ex.join()} onClick={() => runExample(ex)}>
                    {ex.slice(0, 3).join(" · ")}
                  </button>
                ))}
              </div>
            </div>
          )}
        </main>
      </div>
      </div>
    </>
  );
}
