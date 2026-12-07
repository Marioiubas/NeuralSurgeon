import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` proxies the API to a running `neuralsurgeon open --no-browser`.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../neuralsurgeon/ui_dist", emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:7777" } },
});
