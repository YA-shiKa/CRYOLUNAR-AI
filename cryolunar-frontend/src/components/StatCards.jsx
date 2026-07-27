import { zoneStatistics, ZONE_META, modelMetrics, missionMeta } from '../data/sampleData';

export default function StatCards() {
  return (
    <section className="stat-grid">
      <div className="panel zone-panel">
        <span className="eyebrow">Zone Coverage</span>
        <div className="zone-bars">
          {[3, 2, 1, 0].map((z) => (
            <div className="zone-bar-row" key={z}>
              <span className="zone-bar-label">
                <span className="zone-dot" style={{ background: ZONE_META[z].color }} />
                {ZONE_META[z].label}
              </span>
              <div className="zone-bar-track">
                <div
                  className="zone-bar-fill"
                  style={{ width: `${Math.max(2, zoneStatistics[z].coveragePct)}%`, background: ZONE_META[z].color }}
                />
              </div>
              <span className="mono zone-bar-pct">{zoneStatistics[z].coveragePct}%</span>
            </div>
          ))}
        </div>
      </div>

      <MetricCard
        label="Model Test Accuracy"
        value={(modelMetrics.testAcc * 100).toFixed(1)}
        unit="%"
        sub={`F1 ${modelMetrics.testF1.toFixed(3)} · ${modelMetrics.params.toLocaleString()} params`}
      />
      <MetricCard
        label="MC Dropout Passes"
        value={modelMetrics.mcPasses}
        unit="×"
        sub="Epistemic uncertainty per pixel"
      />
      <MetricCard
        label="Scene Surveyed"
        value={missionMeta.sceneAreaKm2}
        unit="km²"
        sub={`${missionMeta.resolutionM}m/px DFSAR resolution`}
      />
    </section>
  );
}

function MetricCard({ label, value, unit, sub }) {
  return (
    <div className="panel metric-card">
      <span className="eyebrow">{label}</span>
      <div className="metric-value-row">
        <span className="mono metric-value">{value}</span>
        <span className="mono metric-unit">{unit}</span>
      </div>
      <span className="metric-sub">{sub}</span>
    </div>
  );
}
