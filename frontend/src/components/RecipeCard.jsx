import { useState } from "react";

/* One pip per ingredient in the recipe: filled means it is on your shelf,
 * hollow means it goes on the shopping list, pale means it is a pantry
 * staple the system assumes you already have. */
function MatchMeter({ have, need, staples }) {
  const total = have + staples + need;
  const pips = [
    ...Array(have).fill("have"),
    ...Array(staples).fill("staple"),
    ...Array(need).fill("need"),
  ];
  return (
    <div className="meter">
      <div
        className="pips"
        role="img"
        aria-label={`${have} of ${total} ingredients on hand, ${need} to buy`}
      >
        {pips.map((kind, i) => (
          <span
            key={i}
            className="pip"
            data-have={kind === "have"}
            data-staple={kind === "staple"}
          />
        ))}
      </div>
      <span className="meter-count">
        {have}/{total} on hand
        {staples > 0 && <em style={{ fontStyle: "normal", opacity: 0.6 }}> · {staples} staple{staples > 1 ? "s" : ""}</em>}
      </span>
    </div>
  );
}

export default function RecipeCard({ recipe, rank }) {
  const [open, setOpen] = useState(false);

  return (
    <li className="card">
      <div className="rank">{String(rank).padStart(2, "0")}</div>

      <div>
        <h3 className="card-title">{recipe.name}</h3>

        <div className="card-meta">
          <span>{recipe.minutes} min</span>
          <span>{recipe.n_steps} steps</span>
          {recipe.avg_rating != null && recipe.n_ratings >= 3 && (
            <span>
              {recipe.avg_rating.toFixed(1)}★ · {recipe.n_ratings} ratings
            </span>
          )}
          {recipe.source === "curated" && <span className="curated">curated</span>}
        </div>

        <MatchMeter
          have={recipe.matched.length}
          need={recipe.missing.length}
          staples={recipe.n_staples_assumed}
        />

        <div className="ingredient-split">
          {recipe.matched.map((n) => (
            <span key={n} className="tag" data-kind="have">
              {n}
            </span>
          ))}
          {recipe.missing.map((n) => (
            <span key={n} className="tag" data-kind="need">
              + {n}
            </span>
          ))}
        </div>

        <p className="why">{recipe.reason}</p>

        <button className="steps-toggle" onClick={() => setOpen((v) => !v)}>
          {open ? "Hide method" : `Method · ${recipe.n_steps} steps`}
        </button>

        {open && (
          <ol className="steps">
            {recipe.steps.map((s, i) => (
              <li key={i}>{s}</li>
            ))}
          </ol>
        )}
      </div>
    </li>
  );
}
