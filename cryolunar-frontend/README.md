# CryoLunar AI — Mission Console (Frontend)

React + Vite dashboard for the CryoLunar AI subsurface ice detection pipeline.
Built for the Bharatiya Antariksh Hackathon 2026 demo.

## What's here

A single-page "mission console" that visualises everything the Python
pipeline (`pipeline.py`) produces:

- **Hero radar scope** — ice probability heatmap with a live sweep overlay
- **Pipeline strip** — the 8 real pipeline stages (ingestion → traverse planning)
- **Zone coverage + model metrics** — accuracy, F1, MC-dropout passes
- **Landing site ranker** — top candidates with score breakdowns
- **Rover traverse map** — A* path overlaid on the zone classification grid
- **Charts** — zone coverage donut, training convergence, top-site radar
- **Live inference panel** — drag/drop upload wired to hit a backend endpoint

## Run it

```bash
npm install
npm run dev       # http://localhost:5173
```

```bash
npm run build     # production build -> dist/
npm run preview   # serve the build locally
```

## Data: demo vs. live

Right now every chart and map reads from `src/data/sampleData.js` — a
deterministic synthetic scene shaped exactly like the real pipeline's output
(`ice_mapper_adapter.generate_ice_map()`, `landing_site_ranker`,
`path_planner`, `train_adapter` history). Zone colours and score weights are
copied verbatim from the backend so the demo never contradicts the model.

### Wiring up your `model.pkl` for live inference

The **Live Inference** panel (`src/components/InferencePanel.jsx`) already
has the upload UI and fetch call built — it just needs a backend route to
call. The fastest path:

1. Wrap your trained model behind a small FastAPI service that loads
   `model.pkl` (or the `.pt` checkpoint from `train_adapter.py`) and exposes:

   ```python
   POST /api/predict
   # multipart form: scene_files = [dfsar.tif, ohrc.tif, dem.tif]
   # -> { "prob_map": [[...]], "zone_map": [[...]], "uncertainty": [[...]], "statistics": {...} }
   ```

   Reuse `ice_mapper_adapter.IceMapper.generate_ice_map()` for the heavy
   lifting — it already returns this exact shape.

2. Run it (e.g. `uvicorn app:api --port 8000`), then point the frontend at
   it via an env var:

   ```bash
   # .env.local
   VITE_INFERENCE_ENDPOINT=http://localhost:8000/api/predict
   ```

3. Reload — dropping a scene and clicking **Run Inference** now hits your
   model. Until step 1–2 are done, the panel gracefully falls back to a
   clearly-labelled "demo mode" pass so the rest of the console still works
   standalone during judging.

## Design notes

Dark instrument-panel aesthetic (not a generic space gradient): phosphor-cyan
for ice signal, radar-amber for hazard/rover data, monospace telemetry type
for numbers. Zone colours (`#1f2438 / #3468d9 / #f2c14e / #35e08a`) are locked
to `ice_mapper_adapter.ZONE_COLOURS_RGB` in the backend so the frontend can
never visually disagree with the model's own classification.

## Stack

React 19 · Vite · Recharts · plain CSS (custom properties, no framework)
