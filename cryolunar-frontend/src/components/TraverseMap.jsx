// // // import GridCanvas from './GridCanvas';
// // // import { zoneGrid, traverseWaypoints, traverseStats } from '../data/sampleData';

// // // export default function TraverseMap() {
// // //   return (
// // //     <section className="traverse-section">
// // //       <div className="section-head">
// // //         <span className="eyebrow">Rover Path Planner</span>
// // //         <h2 className="section-title-sm">A* traverse across the zone map</h2>
// // //       </div>
// // //       <div className="traverse-grid">
// // //         <div className="panel traverse-map-panel">
// // //           <div className="scope-canvas-frame scope-canvas-frame--sm">
// // //             <GridCanvas
// // //               grid={zoneGrid}
// // //               mode="zone"
// // //               overlayPoints={traverseWaypoints}
// // //               ariaLabel="Rover traverse path overlaid on the ice zone classification map"
// // //             />
// // //           </div>
// // //         </div>
// // //         <div className="traverse-stats">
// // //           <TraverseStat label="Traverse distance" value={traverseStats.distanceKm} unit="km" />
// // //           <TraverseStat label="Est. duration" value={traverseStats.estDurationHrs} unit="hrs" />
// // //           <TraverseStat label="Max slope crossed" value={traverseStats.maxSlopeCrossedDeg} unit="°" />
// // //           <TraverseStat label="Hazard zones avoided" value={traverseStats.hazardZonesAvoided} unit="" />
// // //         </div>
// // //       </div>
// // //     </section>
// // //   );
// // // }

// // // function TraverseStat({ label, value, unit }) {
// // //   return (
// // //     <div className="panel traverse-stat-card">
// // //       <span className="mono traverse-stat-value">{value}<span className="traverse-stat-unit">{unit}</span></span>
// // //       <span className="traverse-stat-label">{label}</span>
// // //     </div>
// // //   );
// // // }
// // import GridCanvas from './GridCanvas';
// // import { traverseStats as sampleStats } from '../data/sampleData';

// // export default function TraverseMap({ locked, analyzing, liveTraverse, liveSites, onAnalyze, canAnalyze }) {
// //   if (locked) {
// //     return (
// //       <section className="traverse-section">
// //         <div className="section-head">
// //           <span className="eyebrow">Rover Path Planner</span>
// //           <h2 className="section-title-sm">A* traverse across the zone map</h2>
// //         </div>
// //         <div className="panel locked-panel">
// //           <span className="locked-icon" aria-hidden="true">⛶</span>
// //           {analyzing ? (
// //             <>
// //               <p className="locked-title">Plotting A* traverse…</p>
// //               <p className="locked-sub">Routing between ranked sites across slope, hazard, and comms cost.</p>
// //             </>
// //           ) : (
// //             <>
// //               <p className="locked-title">Traverse path locked</p>
// //               <p className="locked-sub">
// //                 {canAnalyze
// //                   ? "Click \u201cAnalyze Mission Parameters\u201d to plot the optimal rover path."
// //                   : 'Analyze a scene to unlock the A* traverse overlay.'}
// //               </p>
// //               {canAnalyze && (
// //                 <button className="btn-primary" onClick={onAnalyze}>Analyze Mission Parameters</button>
// //               )}
// //             </>
// //           )}
// //         </div>
// //       </section>
// //     );
// //   }

// //   const feasiblePlans = (liveTraverse || []).filter((p) => p.feasible && p.waypoints?.length);
// //   const plan = feasiblePlans[0];

// //   // Waypoints from the API are in (row, col) pixel space; GridCanvas's
// //   // SVG overlay expects {x, y} in the same coordinate space as the grid
// //   // it's laid over, so col -> x, row -> y.
// //   const overlayPoints = plan
// //     ? plan.waypoints.map((w, i) => ({
// //         x: w.col,
// //         y: w.row,
// //         kind: i === 0 || i === plan.waypoints.length - 1 ? 'endpoint' : 'waypoint',
// //       }))
// //     : [];

// //   // Reconstruct a coarse zone grid isn't available here without the full
// //   // prob/zone map at native res — fall back to a flat dark background
// //   // sized to the scene when no local grid is cached.
// //   const gridSize = plan ? Math.max(...plan.waypoints.flatMap((w) => [w.row, w.col])) + 1 : 64;
// //   const blankGrid = Array.from({ length: gridSize }, () => Array(gridSize).fill(0));

// //   const stats = plan
// //     ? {
// //         distanceKm: (plan.total_distance_m / 1000).toFixed(2),
// //         estDurationHrs: plan.total_time_hours.toFixed(1),
// //         maxSlopeCrossedDeg: plan.max_slope_encountered.toFixed(1),
// //         hazardZonesAvoided: '—',
// //       }
// //     : sampleStats;

// //   return (
// //     <section className="traverse-section">
// //       <div className="section-head">
// //         <span className="eyebrow">Rover Path Planner</span>
// //         <h2 className="section-title-sm">A* traverse across the zone map</h2>
// //         {!plan && (
// //           <p className="section-sub">No feasible traverse found between ranked sites for this scene.</p>
// //         )}
// //       </div>
// //       <div className="traverse-grid">
// //         <div className="panel traverse-map-panel">
// //           <div className="scope-canvas-frame scope-canvas-frame--sm">
// //             <GridCanvas
// //               grid={blankGrid}
// //               mode="zone"
// //               overlayPoints={overlayPoints}
// //               ariaLabel="Rover traverse path overlaid on the ice zone classification map"
// //             />
// //           </div>
// //         </div>
// //         <div className="traverse-stats">
// //           <TraverseStat label="Traverse distance" value={stats.distanceKm} unit="km" />
// //           <TraverseStat label="Est. duration" value={stats.estDurationHrs} unit="hrs" />
// //           <TraverseStat label="Max slope crossed" value={stats.maxSlopeCrossedDeg} unit="°" />
// //           <TraverseStat label="Hazard zones avoided" value={stats.hazardZonesAvoided} unit="" />
// //         </div>
// //       </div>
// //     </section>
// //   );
// // }

// // function TraverseStat({ label, value, unit }) {
// //   return (
// //     <div className="panel traverse-stat-card">
// //       <span className="mono traverse-stat-value">{value}<span className="traverse-stat-unit">{unit}</span></span>
// //       <span className="traverse-stat-label">{label}</span>
// //     </div>
// //   );
// // }

// import GridCanvas from './GridCanvas';
// import { traverseStats as sampleStats } from '../data/sampleData';

// export default function TraverseMap({ locked, analyzing, backgroundZoneMap, liveTraverse, onAnalyze, canAnalyze }) {
//   if (locked) {
//     return (
//       <section className="traverse-section">
//         <div className="section-head">
//           <span className="eyebrow">Rover Path Planner</span>
//           <h2 className="section-title-sm">A* traverse across the zone map</h2>
//         </div>
//         <div className="panel locked-panel">
//           <span className="locked-icon" aria-hidden="true">⛶</span>
//           {analyzing ? (
//             <>
//               <p className="locked-title">Plotting A* traverse…</p>
//               <p className="locked-sub">Routing between ranked sites across slope, hazard, and comms cost.</p>
//             </>
//           ) : (
//             <>
//               <p className="locked-title">Traverse path locked</p>
//               <p className="locked-sub">
//                 {canAnalyze
//                   ? "Click \u201cAnalyze Mission Parameters\u201d to plot the optimal rover path."
//                   : 'Analyze a scene to unlock the A* traverse overlay.'}
//               </p>
//               {canAnalyze && (
//                 <button className="btn-primary" onClick={onAnalyze}>Analyze Mission Parameters</button>
//               )}
//             </>
//           )}
//         </div>
//       </section>
//     );
//   }

//   const feasiblePlans = (liveTraverse || []).filter((p) => p.feasible && p.waypoints?.length);
//   const plan = feasiblePlans[0];

//   const gridSize = backgroundZoneMap?.length ?? 96;

//   // Waypoints are (row, col) in native scene pixels; the background grid
//   // is downsampled to gridSize x gridSize by /predict's _downsample(),
//   // so waypoints need the same nearest-index scaling applied to line up.
//   // sceneShape isn't sent back by /analyze, so it's inferred from the
//   // waypoints' own max extent — good enough since A* paths run through
//   // most of the scene, but pass scene_shape through explicitly if you
//   // need this exact for a tightly-cropped path.
//   const nativeExtent = plan
//     ? Math.max(...plan.waypoints.flatMap((w) => [w.row, w.col])) + 1
//     : gridSize;

//   const overlayPoints = plan
//     ? plan.waypoints.map((w, i) => ({
//         x: (w.col / nativeExtent) * gridSize,
//         y: (w.row / nativeExtent) * gridSize,
//         kind: i === 0 || i === plan.waypoints.length - 1 ? 'endpoint' : 'waypoint',
//       }))
//     : [];

//   const blankGrid = backgroundZoneMap ?? Array.from({ length: gridSize }, () => Array(gridSize).fill(0));

//   const stats = plan
//     ? {
//         distanceKm: (plan.total_distance_m / 1000).toFixed(2),
//         estDurationHrs: plan.total_time_hours.toFixed(1),
//         maxSlopeCrossedDeg: plan.max_slope_encountered.toFixed(1),
//         hazardZonesAvoided: '—',
//       }
//     : sampleStats;

//   return (
//     <section className="traverse-section">
//       <div className="section-head">
//         <span className="eyebrow">Rover Path Planner</span>
//         <h2 className="section-title-sm">A* traverse across the zone map</h2>
//         {!plan && (
//           <p className="section-sub">No feasible traverse found between ranked sites for this scene.</p>
//         )}
//       </div>
//       <div className="traverse-grid">
//         <div className="panel traverse-map-panel">
//           <div className="scope-canvas-frame scope-canvas-frame--sm">
//             <GridCanvas
//               grid={blankGrid}
//               mode="zone"
//               overlayPoints={overlayPoints}
//               ariaLabel="Rover traverse path overlaid on the ice zone classification map"
//             />
//           </div>
//         </div>
//         <div className="traverse-stats">
//           <TraverseStat label="Traverse distance" value={stats.distanceKm} unit="km" />
//           <TraverseStat label="Est. duration" value={stats.estDurationHrs} unit="hrs" />
//           <TraverseStat label="Max slope crossed" value={stats.maxSlopeCrossedDeg} unit="°" />
//           <TraverseStat label="Hazard zones avoided" value={stats.hazardZonesAvoided} unit="" />
//         </div>
//       </div>
//     </section>
//   );
// }

// function TraverseStat({ label, value, unit }) {
//   return (
//     <div className="panel traverse-stat-card">
//       <span className="mono traverse-stat-value">{value}<span className="traverse-stat-unit">{unit}</span></span>
//       <span className="traverse-stat-label">{label}</span>
//     </div>
//   );
// }

import GridCanvas from './GridCanvas';
import { traverseStats as sampleStats } from '../data/sampleData';

export default function TraverseMap({ locked, analyzing, backgroundZoneMap, liveTraverse, sceneShape, onAnalyze, canAnalyze }) {
  if (locked) {
    return (
      <section className="traverse-section">
        <div className="section-head">
          <span className="eyebrow">Rover Path Planner</span>
          <h2 className="section-title-sm">A* traverse across the zone map</h2>
        </div>
        <div className="panel locked-panel">
          <span className="locked-icon" aria-hidden="true">⛶</span>
          {analyzing ? (
            <>
              <p className="locked-title">Plotting A* traverse…</p>
              <p className="locked-sub">Routing between ranked sites across slope, hazard, and comms cost.</p>
            </>
          ) : (
            <>
              <p className="locked-title">Traverse path locked</p>
              <p className="locked-sub">
                {canAnalyze
                  ? "Click \u201cAnalyze Mission Parameters\u201d to plot the optimal rover path."
                  : 'Analyze a scene to unlock the A* traverse overlay.'}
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

  const feasiblePlans = (liveTraverse || []).filter((p) => p.feasible && p.waypoints?.length);
  const plan = feasiblePlans[0];

  const gridSize = backgroundZoneMap?.length ?? 96;

  // Waypoints are (row, col) in native scene pixels. The background grid
  // is downsampled to gridSize x gridSize by /predict's _downsample().
  // sceneShape = [H, W] from /analyze gives the exact native extent, so
  // this scaling is now precise rather than inferred from waypoint bounds.
  const [nativeH, nativeW] = sceneShape ?? [gridSize, gridSize];

  const overlayPoints = plan
    ? plan.waypoints.map((w, i) => ({
        x: (w.col / nativeW) * gridSize,
        y: (w.row / nativeH) * gridSize,
        kind: i === 0 || i === plan.waypoints.length - 1 ? 'endpoint' : 'waypoint',
      }))
    : [];

  const blankGrid = backgroundZoneMap ?? Array.from({ length: gridSize }, () => Array(gridSize).fill(0));

  const stats = plan
    ? {
        distanceKm: (plan.total_distance_m / 1000).toFixed(2),
        estDurationHrs: plan.total_time_hours.toFixed(1),
        maxSlopeCrossedDeg: plan.max_slope_encountered.toFixed(1),
        hazardZonesAvoided: '—',
      }
    : sampleStats;

  return (
    <section className="traverse-section">
      <div className="section-head">
        <span className="eyebrow">Rover Path Planner</span>
        <h2 className="section-title-sm">A* traverse across the zone map</h2>
        {!plan && (
          <p className="section-sub">No feasible traverse found between ranked sites for this scene.</p>
        )}
      </div>
      <div className="traverse-grid">
        <div className="panel traverse-map-panel">
          <div className="scope-canvas-frame scope-canvas-frame--sm">
            <GridCanvas
              grid={blankGrid}
              mode="zone"
              overlayPoints={overlayPoints}
              ariaLabel="Rover traverse path overlaid on the ice zone classification map"
            />
          </div>
        </div>
        <div className="traverse-stats">
          <TraverseStat label="Traverse distance" value={stats.distanceKm} unit="km" />
          <TraverseStat label="Est. duration" value={stats.estDurationHrs} unit="hrs" />
          <TraverseStat label="Max slope crossed" value={stats.maxSlopeCrossedDeg} unit="°" />
          <TraverseStat label="Hazard zones avoided" value={stats.hazardZonesAvoided} unit="" />
        </div>
      </div>
    </section>
  );
}

function TraverseStat({ label, value, unit }) {
  return (
    <div className="panel traverse-stat-card">
      <span className="mono traverse-stat-value">{value}<span className="traverse-stat-unit">{unit}</span></span>
      <span className="traverse-stat-label">{label}</span>
    </div>
  );
}