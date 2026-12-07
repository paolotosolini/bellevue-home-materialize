import { defineConfig } from "vite";

export default defineConfig({
  // relative base: the same build works at / and under /<repo>/ on GitHub Pages
  base: "./",
  server: { port: 5180, strictPort: true },
  build: { target: "esnext" },
  optimizeDeps: { exclude: ["@mediapipe/tasks-vision"], esbuildOptions: { target: "esnext" } },
});
