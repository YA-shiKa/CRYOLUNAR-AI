// import { useState } from 'react';
// import { landingSites, scoringWeights } from '../data/sampleData';

// export default function LandingSites() {
//   const [openId, setOpenId] = useState(landingSites[0]?.id);

//   return (
//     <section className="landing-sites">
//       <div className="section-head">
//         <span className="eyebrow">Landing Site Ranker</span>
//         <h2 className="section-title-sm">Top candidates, scored and ready</h2>
//         <p className="section-sub">
//           Score = {scoringWeights.icePprobability}×Ice + {scoringWeights.slopeSafety}×Slope +
//           {' '}{scoringWeights.hazardClearance}×Hazard + {scoringWeights.communicationWindow}×Comms
//         </p>
//       </div>

//       <div className="site-list">
//         {landingSites.map((s, i) => {
//           const open = openId === s.id;
//           return (
//             <div className={`site-card ${open ? 'site-card--open' : ''}`} key={s.id}>
//               <button className="site-card-head" onClick={() => setOpenId(open ? null : s.id)}>
//                 <span className="mono site-rank">{String(i + 1).padStart(2, '0')}</span>
//                 <div className="site-name-block">
//                   <span className="site-name">{s.name}</span>
//                   <span className="mono site-coords">{s.lat.toFixed(2)}°, {s.lon.toFixed(2)}°</span>
//                 </div>
//                 <div className="site-score-block">
//                   <span className="mono site-score">{s.score.toFixed(3)}</span>
//                   <span className="site-score-label">composite score</span>
//                 </div>
//                 <span className={`site-chevron ${open ? 'site-chevron--open' : ''}`} aria-hidden="true">▾</span>
//               </button>
//               {open && (
//                 <div className="site-card-body">
//                   <ScoreBar label="Ice probability" value={s.iceScore} color="var(--ice-cyan)" />
//                   <ScoreBar label="Slope safety" value={s.slopeScore} color="var(--zone-high)" />
//                   <ScoreBar label="Hazard clearance" value={s.hazardScore} color="var(--zone-med)" />
//                   <ScoreBar label="Comms window" value={s.commsScore} color="var(--zone-low)" />
//                   <div className="site-meta-row">
//                     <span className="mono">SLOPE {s.slopeDeg}°</span>
//                     <span className="mono">ELEV {s.elevationM} m</span>
//                   </div>
//                 </div>
//               )}
//             </div>
//           );
//         })}
//       </div>
//     </section>
//   );
// }

// function ScoreBar({ label, value, color }) {
//   return (
//     <div className="score-bar-row">
//       <span className="score-bar-label">{label}</span>
//       <div className="score-bar-track">
//         <div className="score-bar-fill" style={{ width: `${value * 100}%`, background: color }} />
//       </div>
//       <span className="mono score-bar-value">{value.toFixed(2)}</span>
//     </div>
//   );
// }
import { useState } from 'react';
import { landingSites as sampleSites, scoringWeights } from '../data/sampleData';

export default function LandingSites({ locked, analyzing, liveSites, onAnalyze, canAnalyze }) {
  const [openId, setOpenId] = useState(null);

  if (locked) {
    return (
      <section className="landing-sites">
        <div className="section-head">
          <span className="eyebrow">Landing Site Ranker</span>
          <h2 className="section-title-sm">Top candidates, scored and ready</h2>
        </div>
        <div className="panel locked-panel">
          <span className="locked-icon" aria-hidden="true">⛶</span>
          {analyzing ? (
            <>
              <p className="locked-title">Scoring candidate basins…</p>
              <p className="locked-sub">Ranking ice probability, slope safety, hazard clearance, and comms window.</p>
            </>
          ) : (
            <>
              <p className="locked-title">Landing sites locked</p>
              <p className="locked-sub">
                {canAnalyze
                  ? "Click \u201cAnalyze Mission Parameters\u201d to calculate optimal landing basins."
                  : 'Run inference on a scene first, then analyze it to unlock ranked landing sites.'}
              </p>
              {canAnalyze && (
                <button className="btn-primary" onClick={onAnalyze}>Analyze Mission Parameters</button>
              )}
            </>
          )}
        </div>
      </section>
    );
  }

  // Live mode — API sites use snake_case keys (see LandingSite.to_dict());
  // normalise so the render code below stays identical to the sample-data shape.
  const sites = (liveSites || []).map((s) => ({
    id: s.site_id,
    name: s.site_id,
    lat: s.lat,
    lon: s.lon,
    score: s.composite_score,
    iceScore: s.ice_probability,
    slopeScore: s.slope_score,
    hazardScore: s.hazard_score,
    commsScore: s.communication_score,
    slopeDeg: s.slope_deg,
    elevationM: s.row, // no elevation from live API — falls back to row index
    terrainClass: s.terrain_class,
  }));

  const active = openId ?? sites[0]?.id;

  return (
    <section className="landing-sites">
      <div className="section-head">
        <span className="eyebrow">Landing Site Ranker</span>
        <h2 className="section-title-sm">Top candidates, scored and ready</h2>
        <p className="section-sub">
          Score = {scoringWeights.icePprobability}×Ice + {scoringWeights.slopeSafety}×Slope +
          {' '}{scoringWeights.hazardClearance}×Hazard + {scoringWeights.communicationWindow}×Comms
        </p>
      </div>

      <div className="site-list">
        {sites.length === 0 && (
          <div className="panel">
            <p className="body-text">No sites met the safety constraints for this scene.</p>
          </div>
        )}
        {sites.map((s, i) => {
          const open = active === s.id;
          return (
            <div className={`site-card ${open ? 'site-card--open' : ''}`} key={s.id}>
              <button className="site-card-head" onClick={() => setOpenId(open ? null : s.id)}>
                <span className="mono site-rank">{String(i + 1).padStart(2, '0')}</span>
                <div className="site-name-block">
                  <span className="site-name">{s.name}</span>
                  <span className="mono site-coords">{s.lat?.toFixed(2)}°, {s.lon?.toFixed(2)}°</span>
                </div>
                <div className="site-score-block">
                  <span className="mono site-score">{s.score?.toFixed(3)}</span>
                  <span className="site-score-label">composite score</span>
                </div>
                <span className={`site-chevron ${open ? 'site-chevron--open' : ''}`} aria-hidden="true">▾</span>
              </button>
              {open && (
                <div className="site-card-body">
                  <ScoreBar label="Ice probability" value={s.iceScore} color="var(--ice-cyan)" />
                  <ScoreBar label="Slope safety" value={s.slopeScore} color="var(--zone-high)" />
                  <ScoreBar label="Hazard clearance" value={s.hazardScore} color="var(--zone-med)" />
                  <ScoreBar label="Comms window" value={s.commsScore} color="var(--zone-low)" />
                  <div className="site-meta-row">
                    <span className="mono">SLOPE {s.slopeDeg}°</span>
                    <span className="mono">{s.terrainClass}</span>
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}

function ScoreBar({ label, value, color }) {
  return (
    <div className="score-bar-row">
      <span className="score-bar-label">{label}</span>
      <div className="score-bar-track">
        <div className="score-bar-fill" style={{ width: `${(value ?? 0) * 100}%`, background: color }} />
      </div>
      <span className="mono score-bar-value">{(value ?? 0).toFixed(2)}</span>
    </div>
  );
}