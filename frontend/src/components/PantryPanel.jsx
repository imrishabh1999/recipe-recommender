import { useEffect, useRef, useState } from "react";
import { searchIngredients } from "../api.js";

const DIETS = [
  { id: "vegetarian", label: "veg" },
  { id: "vegan", label: "vegan" },
  { id: "gluten_free", label: "gluten-free" },
];

export default function PantryPanel({
  items,
  onAdd,
  onRemove,
  heroes,
  unmatched,
  maxMinutes,
  setMaxMinutes,
  diets,
  toggleDiet,
  maxMissing,
  setMaxMissing,
  onSubmit,
  busy,
}) {
  const [text, setText] = useState("");
  const [options, setOptions] = useState([]);
  const [cursor, setCursor] = useState(-1);
  const boxRef = useRef(null);

  // Debounced so a fast typist does not fire a request per keystroke.
  useEffect(() => {
    const q = text.trim();
    if (q.length < 2) {
      setOptions([]);
      return;
    }
    const timer = setTimeout(() => {
      searchIngredients(q)
        .then((list) => setOptions(list.filter((n) => !items.includes(n))))
        .catch(() => setOptions([]));
    }, 140);
    return () => clearTimeout(timer);
  }, [text, items]);

  useEffect(() => {
    function away(e) {
      if (boxRef.current && !boxRef.current.contains(e.target)) setOptions([]);
    }
    document.addEventListener("mousedown", away);
    return () => document.removeEventListener("mousedown", away);
  }, []);

  function commit(value) {
    // A typed line may hold several ingredients. Split on commas so
    // "chicken, rice, yogurt" becomes three chips, but keep spaces intact
    // because "olive oil" and "green chile" are single ingredients.
    const parts = value
      .split(",")
      .map((p) => p.trim().toLowerCase())
      .filter(Boolean);
    if (!parts.length) return;
    parts.forEach(onAdd);
    setText("");
    setOptions([]);
    setCursor(-1);
  }

  function onKeyDown(e) {
    if (e.key === "ArrowDown" && options.length) {
      e.preventDefault();
      setCursor((c) => (c + 1) % options.length);
    } else if (e.key === "ArrowUp" && options.length) {
      e.preventDefault();
      setCursor((c) => (c <= 0 ? options.length - 1 : c - 1));
    } else if (e.key === "Enter") {
      e.preventDefault();
      commit(cursor >= 0 && options[cursor] ? options[cursor] : text);
    } else if (e.key === "Backspace" && !text && items.length) {
      onRemove(items[items.length - 1]);
    } else if (e.key === "Escape") {
      setOptions([]);
    }
  }

  return (
    <aside className="panel">
      <div className="panel-head">
        <span aria-hidden="true">▪</span> On the shelf
        <span>{items.length}</span>
      </div>

      <div className="panel-body">
        <label className="field-label" htmlFor="pantry-input">
          Add an ingredient
        </label>
        <div className="combo" ref={boxRef}>
          <input
            id="pantry-input"
            value={text}
            placeholder="paneer, chicken, rice…"
            aria-describedby="combo-hint"
            autoComplete="off"
            onChange={(e) => {
              setText(e.target.value);
              setCursor(-1);
            }}
            onKeyDown={onKeyDown}
          />
          {options.length > 0 && (
            <div className="suggestions" role="listbox">
              {options.map((name, i) => (
                <button
                  key={name}
                  role="option"
                  aria-selected={i === cursor}
                  data-active={i === cursor}
                  onMouseEnter={() => setCursor(i)}
                  onClick={() => commit(name)}
                >
                  {name}
                </button>
              ))}
            </div>
          )}
        </div>

        <p id="combo-hint" className="field-label" style={{ margin: "7px 0 0", letterSpacing: "0.04em", textTransform: "none" }}>
          Separate with commas. Enter to add.
        </p>

        {items.length === 0 && (
          <p className="chips-empty">nothing on the shelf yet</p>
        )}

        <div className="chips">
          {items.map((name) => (
            <span
              key={name}
              className="chip"
              data-hero={heroes.includes(name)}
              data-unknown={unmatched.includes(name)}
            >
              {name}
              <button onClick={() => onRemove(name)} aria-label={`Remove ${name}`}>
                ×
              </button>
            </span>
          ))}
        </div>

        <div className="divider" />

        <div className="filter-block">
          <p className="block-label">Narrow it down</p>

        <div className="control-row">
          <label className="field-label" htmlFor="time-range">
            Time limit
          </label>
          <span className="control-value">
            {maxMinutes >= 240 ? "any" : `${maxMinutes} min`}
          </span>
        </div>
        <input
          id="time-range"
          type="range"
          min="10"
          max="240"
          step="5"
          value={maxMinutes}
          onChange={(e) => setMaxMinutes(Number(e.target.value))}
        />

        <div className="control-row" style={{ marginTop: 14 }}>
          <label className="field-label" htmlFor="missing-range">
            Shopping allowed
          </label>
          <span className="control-value">
            {maxMissing === 0 ? "nothing" : `${maxMissing} item${maxMissing > 1 ? "s" : ""}`}
          </span>
        </div>
        <input
          id="missing-range"
          type="range"
          min="0"
          max="6"
          step="1"
          value={maxMissing}
          onChange={(e) => setMaxMissing(Number(e.target.value))}
        />

        <div style={{ marginTop: 16 }}>
          <span className="field-label">Diet</span>
          <div className="toggle-row">
            {DIETS.map((d) => (
              <button
                key={d.id}
                className="toggle"
                aria-pressed={diets.includes(d.id)}
                onClick={() => toggleDiet(d.id)}
              >
                {d.label}
              </button>
            ))}
          </div>
        </div>
        </div>

        <button className="cook-button" onClick={onSubmit} disabled={busy || !items.length}>
          {busy ? "Looking…" : "Show me what to cook"}
        </button>
      </div>
    </aside>
  );
}
