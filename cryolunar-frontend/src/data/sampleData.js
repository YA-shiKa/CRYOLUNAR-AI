// ============================================================
// Sample / demo data — shaped to match real pipeline output
// (ice_mapper_adapter.generate_ice_map, landing_site_ranker,
//  path_planner, train_adapter history). Swap for live API
// results once the FastAPI inference endpoint is wired up —
// see InferencePanel.jsx.
// ============================================================

// Deterministic PRNG so the demo renders identically every load
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(20260701);

const GRID = 64;

// Ice blob centres mirror utils.py generate_synthetic_labels ice_centers,
// rescaled to a 64x64 demo grid.
const ICE_CENTERS = [
  { cy: 16, cx: 16, r: 8,  peak: 0.92 },
  { cy: 44, cx: 25, r: 6,  peak: 0.87 },
  { cy: 52, cx: 47, r: 7,  peak: 0.81 },
  { cy: 10, cx: 50, r: 5,  peak: 0.58 },
];

function buildProbGrid() {
  const grid = [];
  for (let y = 0; y < GRID; y++) {
    const row = [];
    for (let x = 0; x < GRID; x++) {
      let v = Math.max(0, rand() * 0.08 - 0.02);
      for (const c of ICE_CENTERS) {
        const d = Math.hypot(y - c.cy, x - c.cx);
        const contribution = c.peak * Math.exp(-(d * d) / (2 * (c.r * 0.62) ** 2));
        v = Math.max(v, contribution);
      }
      row.push(Math.min(1, v));
    }
    grid.push(row);
  }
  return grid;
}

export const iceProbGrid = buildProbGrid();

function classify(p) {
  if (p >= 0.75) return 3;
  if (p >= 0.45) return 2;
  if (p >= 0.20) return 1;
  return 0;
}

export const zoneGrid = iceProbGrid.map((row) => row.map(classify));

export const uncertaintyGrid = iceProbGrid.map((row) =>
  row.map((p) => Math.min(0.4, Math.abs(p - 0.5) < 0.25 ? 0.18 + rand() * 0.12 : rand() * 0.06))
);

export const ZONE_META = {
  3: { label: 'Zone A — High',   sub: '>75% confidence',   color: '#35e08a' },
  2: { label: 'Zone B — Medium', sub: '45–75% confidence', color: '#f2c14e' },
  1: { label: 'Zone C — Low',    sub: '20–45% confidence', color: '#3468d9' },
  0: { label: 'No Ice',          sub: '<20% confidence',   color: '#1f2438' },
};

function computeStats(probGrid, zGrid) {
  const total = GRID * GRID;
  const counts = { 0: 0, 1: 0, 2: 0, 3: 0 };
  let probSum = { 0: 0, 1: 0, 2: 0, 3: 0 };
  for (let y = 0; y < GRID; y++) {
    for (let x = 0; x < GRID; x++) {
      const z = zGrid[y][x];
      counts[z]++;
      probSum[z] += probGrid[y][x];
    }
  }
  const out = {};
  for (const z of [3, 2, 1, 0]) {
    out[z] = {
      pixelCount: counts[z],
      coveragePct: +((100 * counts[z]) / total).toFixed(2),
      meanProbability: counts[z] ? +(probSum[z] / counts[z]).toFixed(3) : 0,
    };
  }
  return out;
}

export const zoneStatistics = computeStats(iceProbGrid, zoneGrid);

// ── Landing sites (multi-criteria score, matches landing_site_ranker weights) ──
export const scoringWeights = {
  icePprobability: 0.45,
  slopeSafety: 0.30,
  hazardClearance: 0.15,
  communicationWindow: 0.10,
};

export const landingSites = [
  { id: 'LS-01', name: 'Shackleton Rim North', lat: -89.54, lon: 129.2, iceScore: 0.91, slopeScore: 0.88, hazardScore: 0.94, commsScore: 0.82, slopeDeg: 4.2, elevationM: -1730 },
  { id: 'LS-02', name: 'de Gerlache Plateau',  lat: -88.51, lon: 273.4, iceScore: 0.84, slopeScore: 0.93, hazardScore: 0.90, commsScore: 0.76, slopeDeg: 3.1, elevationM: -1512 },
  { id: 'LS-03', name: 'Cabeus Ridge East',    lat: -84.90, lon: 35.7,  iceScore: 0.78, slopeScore: 0.81, hazardScore: 0.85, commsScore: 0.69, slopeDeg: 6.0, elevationM: -2870 },
  { id: 'LS-04', name: 'Haworth Terrace',      lat: -87.42, lon: 6.8,   iceScore: 0.66, slopeScore: 0.90, hazardScore: 0.88, commsScore: 0.71, slopeDeg: 3.9, elevationM: -1960 },
  { id: 'LS-05', name: 'Sverdrup Basin South', lat: -88.90, lon: 168.3, iceScore: 0.58, slopeScore: 0.85, hazardScore: 0.79, commsScore: 0.64, slopeDeg: 5.4, elevationM: -2210 },
].map((s) => ({
  ...s,
  score: +(
    scoringWeights.icePprobability * s.iceScore +
    scoringWeights.slopeSafety * s.slopeScore +
    scoringWeights.hazardClearance * s.hazardScore +
    scoringWeights.communicationWindow * s.commsScore
  ).toFixed(3),
})).sort((a, b) => b.score - a.score);

// ── Rover traverse (A* waypoints between top 2 sites) ──
export const traverseWaypoints = [
  { x: 16, y: 16, label: 'Landing Site A', kind: 'start' },
  { x: 19, y: 20, kind: 'waypoint' },
  { x: 21, y: 26, kind: 'waypoint' },
  { x: 24, y: 33, kind: 'waypoint' },
  { x: 23, y: 40, kind: 'waypoint' },
  { x: 25, y: 44, label: 'Landing Site B', kind: 'end' },
];

export const traverseStats = {
  distanceKm: 4.86,
  estDurationHrs: 202,
  maxSlopeCrossedDeg: 9.1,
  hazardZonesAvoided: 3,
};

// ── Training history (matches train.py history dict) ──
export const trainingHistory = Array.from({ length: 42 }, (_, i) => {
  const epoch = i + 1;
  const trainLoss = 1.35 * Math.exp(-epoch / 14) + 0.06 + rand() * 0.02;
  const valLoss = 1.42 * Math.exp(-epoch / 15) + 0.09 + rand() * 0.03;
  const trainAcc = 1 - 0.85 * Math.exp(-epoch / 12) - rand() * 0.01;
  const valAcc = 1 - 0.85 * Math.exp(-epoch / 13) - rand() * 0.02;
  return {
    epoch,
    train_loss: +trainLoss.toFixed(4),
    val_loss: +valLoss.toFixed(4),
    train_acc: +Math.min(0.97, trainAcc).toFixed(4),
    val_acc: +Math.min(0.93, valAcc).toFixed(4),
  };
});

export const modelMetrics = {
  testAcc: 0.911,
  testF1: 0.887,
  rocAuc: 0.947,
  bestValLoss: trainingHistory[trainingHistory.length - 1].val_loss,
  params: 4218563,
  mcPasses: 50,
};

export const pipelineStages = [
  { n: '01', key: 'ingestion',   label: 'Data Ingestion',    detail: 'DFSAR L/S-band + OHRC + LOLA DEM' },
  { n: '02', key: 'preprocess',  label: 'Preprocessing',     detail: 'Radiometric cal · Lee speckle · coreg' },
  { n: '03', key: 'features',    label: 'Feature Extraction',detail: 'CPR anomaly · GLCM · thermal proxy' },
  { n: '04', key: 'model',       label: 'Dual-Branch CNN',   detail: 'CBAM attention fusion' },
  { n: '05', key: 'uncertainty', label: 'MC Dropout',        detail: '50 stochastic forward passes' },
  { n: '06', key: 'mapping',     label: 'Ice Mapping',       detail: 'Zone A/B/C probability surface' },
  { n: '07', key: 'ranking',     label: 'Site Ranking',      detail: 'Multi-criteria landing score' },
  { n: '08', key: 'planning',    label: 'Traverse Planning', detail: 'A* rover path optimisation' },
];

export const missionMeta = {
  sceneLabel: 'Lunar South Pole — DFSAR Y4R+MPCP tile 14',
  resolutionM: 75,
  sceneAreaKm2: 236.2,
  lastRun: '2026-06-30 21:42 IST',
};
