import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The dev server proxies /api to the FastAPI backend. The target is overridable
// so a test run can use its own backend port without disturbing a backend the
// developer already has running on the default one.
// A serving allocation can replace its API worker while preserving the viewer URL.
const portFile = process.env.POINT_E_HOME && process.env.SLURM_JOB_ID
  ? join(process.env.POINT_E_HOME, "api-" + process.env.SLURM_JOB_ID + ".port") : null;
const apiTarget = portFile && existsSync(portFile)
  ? "http://127.0.0.1:" + Number(readFileSync(portFile, "utf8").trim())
  : process.env.HW1_API_URL ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  base: "./",
  server: {
    proxy: { "/api": apiTarget },
  },
  build: {
    rollupOptions: {
      output: { manualChunks: { three: ["three"] } },
    },
  },
});
