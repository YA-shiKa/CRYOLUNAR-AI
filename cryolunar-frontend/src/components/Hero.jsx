import GridCanvas from './GridCanvas';
import { iceProbGrid, zoneStatistics, missionMeta, modelMetrics } from '../data/sampleData';

export default function Hero() {
  const zoneA = zoneStatistics[3];
  const zoneB = zoneStatistics[2];

  return (
    <section className="hero">
      <div className="hero-copy">
        <span className="eyebrow">Chandrayaan-2 DFSAR × OHRC Fusion</span>
        <h1 className="hero-title">
          Where the ice
          <br />
          is <em>actually</em> hiding.
        </h1>
        <p className="hero-lede">
          A dual-branch CNN reads dual-frequency radar and optical imagery side by
          side, fuses them with cross-modal attention, and scores subsurface ice
          confidence pixel by pixel across the lunar south pole — with an
          uncertainty estimate attached to every call.
        </p>
        <div className="hero-stat-row">
          <div className="hero-stat">
            <span className="mono hero-stat-value" style={{ color: 'var(--zone-high)' }}>{zoneA.coveragePct}%</span>
            <span className="hero-stat-label">Zone A high-confidence ice</span>
          </div>
          <div className="hero-stat">
            <span className="mono hero-stat-value" style={{ color: 'var(--zone-med)' }}>{zoneB.coveragePct}%</span>
            <span className="hero-stat-label">Zone B medium-confidence</span>
          </div>
          <div className="hero-stat">
            <span className="mono hero-stat-value" style={{ color: 'var(--ice-cyan)' }}>{(modelMetrics.rocAuc * 100).toFixed(1)}</span>
            <span className="hero-stat-label">ROC-AUC on held-out scene</span>
          </div>
        </div>
      </div>

      <div className="hero-scope panel">
        <div className="scope-head">
          <span className="mono scope-label">ICE PROBABILITY — LIVE SCENE</span>
          <span className="mono scope-tag">{missionMeta.sceneLabel}</span>
        </div>
        <div className="scope-canvas-frame">
          <div className="radar-sweep" aria-hidden="true" />
          <GridCanvas grid={iceProbGrid} mode="prob" ariaLabel="Ice probability heatmap of the surveyed lunar scene" />
          <div className="scanline-overlay scope-scanlines" />
          <div className="scope-crosshair" aria-hidden="true" />
        </div>
        <div className="scope-foot">
          <span className="mono">RES {missionMeta.resolutionM}m/px</span>
          <span className="mono">AREA {missionMeta.sceneAreaKm2} km²</span>
          <span className="mono">{missionMeta.lastRun}</span>
        </div>
      </div>
    </section>
  );
}
