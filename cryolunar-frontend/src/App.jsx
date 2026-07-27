// // // import HUDBar from './components/HUDBar';
// // // import Hero from './components/Hero';
// // // import PipelineStrip from './components/PipelineStrip';
// // // import StatCards from './components/StatCards';
// // // import LandingSites from './components/LandingSites';
// // // import TraverseMap from './components/TraverseMap';
// // // import ChartsPanel from './components/ChartsPanel';
// // // import InferencePanel from './components/InferencePanel';
// // // import Footer from './components/Footer';
// // // import './styles/dashboard.css';

// // // export default function App() {
// // //   return (
// // //     <div className="app-shell">
// // //       <HUDBar />
// // //       <main className="app-main">
// // //         <Hero />
// // //         <PipelineStrip />
// // //         <StatCards />
// // //         <LandingSites />
// // //         <TraverseMap />
// // //         <ChartsPanel />
// // //         <InferencePanel />
// // //       </main>
// // //       <Footer />
// // //     </div>
// // //   );
// // // }
// // import { useState, useCallback } from 'react';
// // import HUDBar from './components/HUDBar';
// // import Hero from './components/Hero';
// // import PipelineStrip from './components/PipelineStrip';
// // import StatCards from './components/StatCards';
// // import LandingSites from './components/LandingSites';
// // import TraverseMap from './components/TraverseMap';
// // import ChartsPanel from './components/ChartsPanel';
// // import InferencePanel from './components/InferencePanel';
// // import Footer from './components/Footer';
// // import './styles/dashboard.css';

// // export default function App() {
// //   // 'idle' -> no scene yet | 'ice_ready' -> map done, sites locked
// //   // 'analyzing' -> ranking in flight | 'analyzed' -> sites + traverse live
// //   const [missionStatus, setMissionStatus] = useState('idle');
// //   const [sceneId, setSceneId] = useState(null);
// //   const [sitesResult, setSitesResult] = useState(null); // { landing_sites, traverse_plans }
// //   const [sitesError, setSitesError] = useState(null);

// //   const handleIceReady = useCallback((id) => {
// //     setSceneId(id);
// //     setSitesResult(null);
// //     setSitesError(null);
// //     setMissionStatus('ice_ready');
// //   }, []);

// //   const handleAnalyze = useCallback(async () => {
// //     if (!sceneId) return;
// //     setMissionStatus('analyzing');
// //     setSitesError(null);
// //     try {
// //       const res = await fetch(`${import.meta.env.VITE_API_BASE || 'http://localhost:8000'}/api/analyze/${sceneId}`, {
// //         method: 'POST',
// //       });
// //       if (!res.ok) {
// //         const detail = await res.json().catch(() => ({}));
// //         throw new Error(detail.detail || `Backend responded ${res.status}`);
// //       }
// //       const data = await res.json();
// //       setSitesResult(data);
// //       setMissionStatus('analyzed');
// //     } catch (err) {
// //       setSitesError(err.message);
// //       setMissionStatus('ice_ready'); // fall back to locked, retryable state
// //     }
// //   }, [sceneId]);

// //   return (
// //     <div className="app-shell">
// //       <HUDBar />
// //       <main className="app-main">
// //         <Hero />
// //         <PipelineStrip />
// //         <StatCards />
// //         <InferencePanel
// //           onIceReady={handleIceReady}
// //           missionStatus={missionStatus}
// //           onAnalyze={handleAnalyze}
// //           sitesError={sitesError}
// //         />
// //         <LandingSites
// //           locked={missionStatus !== 'analyzed'}
// //           analyzing={missionStatus === 'analyzing'}
// //           liveSites={sitesResult?.landing_sites}
// //           onAnalyze={handleAnalyze}
// //           canAnalyze={!!sceneId}
// //         />
// //         <TraverseMap
// //           locked={missionStatus !== 'analyzed'}
// //           analyzing={missionStatus === 'analyzing'}
// //           liveZoneMap={/* filled in by InferencePanel's last ice result if you want live terrain under the locked state */ null}
// //           liveTraverse={sitesResult?.traverse_plans}
// //           liveSites={sitesResult?.landing_sites}
// //           onAnalyze={handleAnalyze}
// //           canAnalyze={!!sceneId}
// //         />
// //         <ChartsPanel />
// //       </main>
// //       <Footer />
// //     </div>
// //   );
// // }

// import { useState, useCallback } from 'react';
// import HUDBar from './components/HUDBar';
// import Hero from './components/Hero';
// import PipelineStrip from './components/PipelineStrip';
// import StatCards from './components/StatCards';
// import LandingSites from './components/LandingSites';
// import TraverseMap from './components/TraverseMap';
// import ChartsPanel from './components/ChartsPanel';
// import InferencePanel from './components/InferencePanel';
// import Footer from './components/Footer';
// import { API_ENDPOINTS } from './config';
// import './styles/dashboard.css';

// export default function App() {
//   const [missionStatus, setMissionStatus] = useState('idle');
//   const [sceneId, setSceneId] = useState(null);
//   const [zoneMap, setZoneMap] = useState(null);       // from /predict, reused by TraverseMap
//   const [sitesResult, setSitesResult] = useState(null);
//   const [sitesError, setSitesError] = useState(null);

//   const handleIceReady = useCallback((id, zmap) => {
//     setSceneId(id);
//     setZoneMap(zmap);
//     setSitesResult(null);
//     setSitesError(null);
//     setMissionStatus('ice_ready');
//   }, []);

//   const handleAnalyze = useCallback(async () => {
//     if (!sceneId) return;
//     setMissionStatus('analyzing');
//     setSitesError(null);
//     try {
//       const res = await fetch(API_ENDPOINTS.analyze(sceneId), { method: 'POST' });
//       if (!res.ok) {
//         const detail = await res.json().catch(() => ({}));
//         throw new Error(detail.detail || `Backend responded ${res.status}`);
//       }
//       const data = await res.json();
//       setSitesResult(data);
//       setMissionStatus('analyzed');
//     } catch (err) {
//       setSitesError(err.message);
//       setMissionStatus('ice_ready'); // fall back to locked, retryable state
//     }
//   }, [sceneId]);

//   return (
//     <div className="app-shell">
//       <HUDBar />
//       <main className="app-main">
//         <Hero />
//         <PipelineStrip />
//         <StatCards />
//         <InferencePanel
//           onIceReady={handleIceReady}
//           missionStatus={missionStatus}
//           onAnalyze={handleAnalyze}
//           sitesError={sitesError}
//         />
//         <LandingSites
//           locked={missionStatus !== 'analyzed'}
//           analyzing={missionStatus === 'analyzing'}
//           liveSites={sitesResult?.landing_sites}
//           onAnalyze={handleAnalyze}
//           canAnalyze={!!sceneId}
//         />
//         <TraverseMap
//           locked={missionStatus !== 'analyzed'}
//           analyzing={missionStatus === 'analyzing'}
//           backgroundZoneMap={zoneMap}
//           liveTraverse={sitesResult?.traverse_plans}
//           onAnalyze={handleAnalyze}
//           canAnalyze={!!sceneId}
//         />
//         <ChartsPanel />
//       </main>
//       <Footer />
//     </div>
//   );
// }
import { useState, useCallback } from 'react';
import HUDBar from './components/HUDBar';
import Hero from './components/Hero';
import PipelineStrip from './components/PipelineStrip';
import StatCards from './components/StatCards';
import LandingSites from './components/LandingSites';
import TraverseMap from './components/TraverseMap';
import ChartsPanel from './components/ChartsPanel';
import InferencePanel from './components/InferencePanel';
import Footer from './components/Footer';
import { API_ENDPOINTS } from './config';
import './styles/dashboard.css';

export default function App() {
  const [missionStatus, setMissionStatus] = useState('idle');
  const [sceneId, setSceneId] = useState(null);
  const [zoneMap, setZoneMap] = useState(null);
  const [sitesResult, setSitesResult] = useState(null);
  const [sitesError, setSitesError] = useState(null);

  const handleIceReady = useCallback((id, zmap) => {
    setSceneId(id);
    setZoneMap(zmap);
    setSitesResult(null);
    setSitesError(null);
    setMissionStatus('ice_ready');
  }, []);

  const handleAnalyze = useCallback(async () => {
    if (!sceneId) return;
    setMissionStatus('analyzing');
    setSitesError(null);
    try {
      const res = await fetch(API_ENDPOINTS.analyze(sceneId), { method: 'POST' });
      if (!res.ok) {
        const detail = await res.json().catch(() => ({}));
        throw new Error(detail.detail || `Backend responded ${res.status}`);
      }
      const data = await res.json();
      setSitesResult(data);
      setMissionStatus('analyzed');
    } catch (err) {
      setSitesError(err.message);
      setMissionStatus('ice_ready');
    }
  }, [sceneId]);

  return (
    <div className="app-shell">
      <HUDBar />
      <main className="app-main">
        <Hero />
        <PipelineStrip />
        <StatCards />
        <InferencePanel
          onIceReady={handleIceReady}
          missionStatus={missionStatus}
          onAnalyze={handleAnalyze}
          sitesError={sitesError}
        />
        <LandingSites
          locked={missionStatus !== 'analyzed'}
          analyzing={missionStatus === 'analyzing'}
          liveSites={sitesResult?.landing_sites}
          onAnalyze={handleAnalyze}
          canAnalyze={!!sceneId}
        />
        <TraverseMap
          locked={missionStatus !== 'analyzed'}
          analyzing={missionStatus === 'analyzing'}
          backgroundZoneMap={zoneMap}
          liveTraverse={sitesResult?.traverse_plans}
          sceneShape={sitesResult?.scene_shape}
          onAnalyze={handleAnalyze}
          canAnalyze={!!sceneId}
        />
        <ChartsPanel />
      </main>
      <Footer />
    </div>
  );
}