import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    // In development the API runs separately on :8000. In production both are
    // served by the same FastAPI process, so relative /api paths just work.
    proxy: { "/api": "http://localhost:8000" },
  },
  build: { outDir: "dist" },
});
