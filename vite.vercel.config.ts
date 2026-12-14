import react from "@vitejs/plugin-react";
import { resolve } from "node:path";
import { defineConfig } from "vite";

export default defineConfig({
  base: "/",
  plugins: [react()],
  publicDir: "public",
  build: {
    outDir: ".vercel-build",
    emptyOutDir: true,
    rollupOptions: {
      input: {
        index: resolve(process.cwd(), "index.html"),
        ru: resolve(process.cwd(), "ru/index.html"),
      },
    },
  },
});
