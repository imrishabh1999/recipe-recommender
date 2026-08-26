/* Thin wrapper around the backend. Relative paths so the same build works
 * against the Vite dev proxy and against FastAPI serving the bundle. */

async function json(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body.detail) detail = typeof body.detail === "string" ? body.detail : detail;
    } catch {
      /* response had no JSON body */
    }
    throw new Error(detail);
  }
  return res.json();
}

export function getHealth() {
  return json("/api/health");
}

export function searchIngredients(query) {
  return json(`/api/ingredients?q=${encodeURIComponent(query)}&limit=10`);
}

export function recommend(payload) {
  return json("/api/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
