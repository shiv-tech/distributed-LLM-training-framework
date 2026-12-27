import { readFileSync } from "node:fs";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwind from "@tailwindcss/vite";

export default defineConfig({
  plugins: [
    react(),
    tailwind(),
    {
      name: "titantrain-asset-notices",
      generateBundle() {
        const files = [
          "echarts/NOTICE",
          "@fontsource-variable/inter/LICENSE",
          "@fontsource/ibm-plex-mono/LICENSE",
          "tailwindcss/LICENSE",
        ];
        const notices = files.map((file) => {
          const path = new URL("./node_modules/" + file, import.meta.url);
          return file + "\n\n" + readFileSync(path, "utf8");
        });
        this.emitFile({
          type: "asset",
          fileName: "NOTICE.txt",
          source: notices.join("\n\n"),
        });
      },
    },
  ],
  server: { proxy: { "/api": "http://127.0.0.1:8123" } },
  build: {
    license: { fileName: "THIRD_PARTY_LICENSES.md" },
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("/node_modules/zrender/")) return "renderer";
          if (id.includes("/node_modules/echarts/")) return "charts";
          if (/node_modules\/(react|react-dom|scheduler)\//.test(id))
            return "react";
        },
      },
    },
  },
});
