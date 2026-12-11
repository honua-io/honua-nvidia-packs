/// <reference types="vite/client" />
import "maplibre-gl/dist/maplibre-gl.css";
import "./styles.css";

import * as maplibregl from "maplibre-gl";
import maplibreWorkerUrl from "maplibre-gl/dist/maplibre-gl-csp-worker.js?url";
import { loadHookipaBundle } from "./data.js";
import { mountHookipaHud, type HookipaHudController } from "./hud.js";
import { mountHookipaMinimap, type HookipaMinimapController } from "./map2d.js";
import { createHookipaScene } from "./scene.js";
import type { HookipaBundle, HookipaSceneController } from "./types.js";

maplibregl.setWorkerUrl(maplibreWorkerUrl);

interface HookipaTwinRuntime {
  readonly bundle: HookipaBundle;
  readonly controller: HookipaSceneController;
  readonly hud: HookipaHudController;
  readonly minimap: HookipaMinimapController;
}

declare global {
  interface Window {
    __hookipaTwin?: HookipaTwinRuntime;
  }
}

function createLoaderOverlay(parent: HTMLElement): {
  setStatus(text: string): void;
  showError(message: string, onRetry: () => void): void;
  hide(): void;
} {
  const overlay = document.createElement("div");
  overlay.className = "hk-loader";
  overlay.setAttribute("role", "status");
  overlay.setAttribute("aria-live", "polite");

  const card = document.createElement("div");
  card.className = "hk-loader-card";

  const head = document.createElement("div");
  head.className = "hk-loader-head";

  const spinner = document.createElement("span");
  spinner.className = "hk-spinner";
  spinner.setAttribute("aria-hidden", "true");

  const title = document.createElement("h2");
  title.className = "hk-loader-title";
  title.textContent = "Hoʻokipa 3D Virtual Twin";

  head.append(spinner, title);

  const status = document.createElement("p");
  status.className = "hk-loader-status";
  status.textContent = "Loading NOAA CUDEM bathymetry & live Maui feeds…";

  card.append(head, status);
  overlay.append(card);
  parent.append(overlay);

  return {
    setStatus(text: string): void {
      status.textContent = text;
    },
    showError(message: string, onRetry: () => void): void {
      spinner.style.display = "none";
      title.textContent = "Unable to Initialize 3D Scene";
      status.textContent = message;
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "hk-pill-btn hk-loader-retry";
      retry.textContent = "Retry Boot";
      retry.addEventListener("click", () => {
        overlay.remove();
        onRetry();
      });
      card.append(retry);
    },
    hide(): void {
      overlay.classList.add("is-hidden");
      window.setTimeout(() => overlay.remove(), 320);
    },
  };
}

let activeRuntime: HookipaTwinRuntime | null = null;

function disposeRuntime(): void {
  if (!activeRuntime) return;
  const rt = activeRuntime;
  activeRuntime = null;
  delete window.__hookipaTwin;
  try {
    rt.minimap.dispose();
  } catch {
    // Ignore teardown errors
  }
  try {
    rt.hud.dispose();
  } catch {
    // Ignore teardown errors
  }
  try {
    rt.controller.dispose();
  } catch {
    // Ignore teardown errors
  }
}

async function boot(): Promise<void> {
  disposeRuntime();

  const appRoot = document.getElementById("app");
  const cesiumContainer = document.getElementById("cesium-container");
  const hudRoot = document.getElementById("hud-root");
  const minimapRoot = document.getElementById("minimap-root");

  if (!appRoot || !cesiumContainer || !hudRoot || !minimapRoot) {
    throw new Error("Missing required mount elements (#app, #cesium-container, #hud-root, #minimap-root).");
  }

  appRoot.dataset.mode = "surf";
  const loader = createLoaderOverlay(appRoot);

  try {
    loader.setStatus("Loading Hoʻokipa CUDEM reef mesh, aerial ortho & metocean feeds…");
    const bundle = await loadHookipaBundle("/data");

    loader.setStatus("Initializing Cesium 3D ocean, reef shader & Venturi wind ribbons…");
    const controller = await createHookipaScene(cesiumContainer, bundle);

    loader.setStatus("Synchronizing 2D MapLibre chart & 5-peak surf telemetry…");
    const hud = mountHookipaHud(hudRoot, controller, bundle);
    const minimap = mountHookipaMinimap(minimapRoot, controller, bundle);

    activeRuntime = { bundle, controller, hud, minimap };
    window.__hookipaTwin = activeRuntime;

    // Fade out loader once the first Cesium frame paints
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        loader.hide();
      });
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    loader.showError(message, () => {
      void boot();
    });
  }
}

window.addEventListener("beforeunload", disposeRuntime);

void boot();
