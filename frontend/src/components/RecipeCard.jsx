import { useState } from "react";

/* Source tags are a grab bag: cuisines, courses, and site cruft like
 * "time-to-make". Only the ones that tell a cook something are worth showing. */
const TAG_NOISE = new Set([
  "time-to-make", "course", "main-ingredient", "preparation", "occasion",
  "cuisine", "dietary", "equipment", "number-of-servings", "taste-mood",
  "easy", "60-minutes-or-less", "30-minutes-or-less", "4-hours-or-less",
  "15-minutes-or-less", "3-steps-or-less", "5-ingredients-or-less",
  "from-scratch", "presentation", "served-hot", "served-cold",
]);

function usefulTags(tags = [], limit = 3) {
  return tags
    .filter((t) => !TAG_NOISE.has(t) && t.length < 22)
    .slice(0, limit)
    .map((t) => t.replace(/-/g, " "));
}

/* Readiness drives the card's colour. A page of twelve results reads as a
 * gradient from "cook this now" to "one shop away" instead of a uniform wall. */
function readiness(missing) {
  if (missing === 0) return { key: "now", label: "cook it now" };
  if (missing <= 2) return { key: "close", label: `${missing} to buy` };
  return { key: "far", label: `${missing} to buy` };
}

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
          <span key={i} className="pip" data-have={kind === "have"} data-staple={kind === "staple"} />
        ))}
      </div>
      <span className="meter-count">
        {have}/{total} on hand
        {staples > 0 && (
          <em style={{ fontStyle: "normal", opacity: 0.55 }}>
            {" "}&middot; {staples} staple{staples > 1 ? "s" : ""}
          </em>
        )}
      </span>
    </div>
  );
}

export default function RecipeCard({ recipe, rank }) {
  const [open, setOpen] = useState(false);
  const tags = usefulTags(recipe.tags);
  const rated = recipe.avg_rating != null && recipe.n_ratings >= 3;
  const ready = readiness(recipe.missing.length);

  return (
    <li className="card" data-ready={ready.key} data-feature={rank === 1}>
      <div className="card-top">
        <span className="readiness" data-ready={ready.key}>
          {ready.label}
        </span>
        <span className="rank">{String(rank).padStart(2, "0")}</span>
      </div>

      <h3 className="card-title">{recipe.name}</h3>

      <div className="card-meta">
        <span>{recipe.minutes} min</span>
        <span>{recipe.n_steps} steps</span>
        {rated && (
          <span>
            {recipe.avg_rating.toFixed(1)}&#9733; from {recipe.n_ratings} cooks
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
          <span key={n} className="tag" data-kind="have">{n}</span>
        ))}
        {recipe.missing.map((n) => (
          <span key={n} className="tag" data-kind="need">+ {n}</span>
        ))}
      </div>

      <p className="why">{recipe.reason}</p>

      <div className="card-foot">
        <button className="steps-toggle" onClick={() => setOpen((v) => !v)}>
          {open ? "Hide method" : `Method \u00b7 ${recipe.n_steps} steps`}
        </button>
        {tags.length > 0 && (
          <div className="cuisine-tags">
            {tags.map((t) => (
              <span key={t} className="cuisine-tag">{t}</span>
            ))}
          </div>
        )}
      </div>

      {open && (
        <ol className="steps">
          {recipe.steps.map((s, i) => (
            <li key={i}>{s}</li>
          ))}
        </ol>
      )}
    </li>
  );
}
