// /**
//  * CryoLunar AI — Shared frontend configuration
//  * ================================================
//  * Single source of truth for backend endpoints. Both InferencePanel
//  * (predict) and App (analyze) read from here so the base URL and
//  * fallback only ever live in one place.
//  *
//  * Env vars (set in .env / .env.local):
//  *   VITE_API_BASE — e.g. http://localhost:8000  (no trailing slash)
//  */

// const DEFAULT_API_BASE = 'http://localhost:8000';

// export const API_BASE = (import.meta.env.VITE_API_BASE || DEFAULT_API_BASE).replace(/\/+$/, '');

// export const API_ENDPOINTS = {
//   health: `${API_BASE}/api/health`,
//   predict: `${API_BASE}/api/predict`,
//   analyze: (sceneId) => `${API_BASE}/api/analyze/${sceneId}`,
// };

// // Kept separate from API_ENDPOINTS.predict because a future deployment
// // might route inference through a different host/CDN than the rest of
// // the API (e.g. a GPU-backed endpoint) — VITE_INFERENCE_ENDPOINT lets
// // that be overridden independently without touching API_BASE.
// export const INFERENCE_ENDPOINT = import.meta.env.VITE_INFERENCE_ENDPOINT || API_ENDPOINTS.predict;

/**
 * CryoLunar AI — Shared frontend configuration
 * ================================================
 * Single source of truth for backend endpoints.
 *
 * Env vars (set in .env / .env.local):
 *   VITE_API_BASE — e.g. http://localhost:8000  (no trailing slash)
 */

const DEFAULT_API_BASE = 'http://localhost:8000';

export const API_BASE = (import.meta.env.VITE_API_BASE || DEFAULT_API_BASE).replace(/\/+$/, '');

export const API_ENDPOINTS = {
  health: `${API_BASE}/api/health`,
  predict: `${API_BASE}/api/predict`,
  uploadRaw: (filename, sceneId) =>
    `${API_BASE}/api/upload_raw?filename=${encodeURIComponent(filename)}&scene_id=${sceneId}`,
  predictFromDir: (sceneId) => `${API_BASE}/api/predict_from_dir/${sceneId}`,
  analyze: (sceneId) => `${API_BASE}/api/analyze/${sceneId}`,
};

export const INFERENCE_ENDPOINT = import.meta.env.VITE_INFERENCE_ENDPOINT || API_ENDPOINTS.predict;