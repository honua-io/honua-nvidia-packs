import path from "node:path";
import { defineConfig } from "vite";

const sdkRoot = path.resolve(__dirname, "../../../honua-sdk-js");

export default defineConfig({
  resolve: {
    dedupe: ["maplibre-gl"],
    alias: {
      "@honua/sdk-js/controls/swipe": path.join(sdkRoot, "dist/src/controls/swipe-control.js"),
      "@honua/sdk-js/controls/layer-list": path.join(sdkRoot, "dist/src/controls/layer-list.js"),
      "@honua/sdk-js/controls/legend": path.join(sdkRoot, "dist/src/controls/legend.js"),
      "@honua/sdk-js/controls/basemap-switcher": path.join(sdkRoot, "dist/src/controls/basemap-switcher.js"),
      "@honua/sdk-js/exploration": path.join(sdkRoot, "dist/src/exploration/index.js"),
      "@honua/sdk-js/interactions": path.join(sdkRoot, "dist/src/interactions/index.js"),
      "@honua/sdk-js/style": path.join(sdkRoot, "dist/src/style/index.js"),
      "@honua/design-kit": path.join(sdkRoot, "examples/_kit/design/index.css"),
    },
  },
  server: {
    port: 5179,
    open: false,
    fs: { allow: [sdkRoot, __dirname] },
    proxy: {
      "/noaa-tiles": {
        target: "https://stormscdn.ngs.noaa.gov",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/noaa-tiles/, ""),
      },
    },
  },
  build: {
    target: "es2022",
    sourcemap: true,
  },
});
