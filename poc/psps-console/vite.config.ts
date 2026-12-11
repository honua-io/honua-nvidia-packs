import path from "node:path";
import { defineConfig } from "vite";
import { viteStaticCopy } from "vite-plugin-static-copy";

const sdkRoot = path.resolve(__dirname, "../../../honua-sdk-js");
const cesiumBuild = path.resolve(__dirname, "node_modules/cesium/Build/Cesium");

export default defineConfig({
  define: {
    CESIUM_BASE_URL: JSON.stringify("/cesium"),
  },
  plugins: [
    viteStaticCopy({
      targets: [
        { src: path.join(cesiumBuild, "Workers"), dest: "cesium" },
        { src: path.join(cesiumBuild, "ThirdParty"), dest: "cesium" },
        { src: path.join(cesiumBuild, "Assets"), dest: "cesium" },
        { src: path.join(cesiumBuild, "Widgets"), dest: "cesium" },
      ],
    }),
  ],
  resolve: {
    dedupe: ["maplibre-gl", "cesium"],
    alias: {
      "@honua/sdk-js/scene-workspace": path.join(sdkRoot, "dist/src/scene-workspace/index.js"),
      "@honua/sdk-js/exploration": path.join(sdkRoot, "dist/src/exploration/index.js"),
    },
  },
  server: {
    port: 5188,
    open: false,
    fs: { allow: [sdkRoot, __dirname] },
  },
  build: {
    target: "es2022",
    sourcemap: true,
    chunkSizeWarningLimit: 5000,
  },
});
