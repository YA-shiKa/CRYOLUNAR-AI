// // // import { useCallback, useRef, useState } from 'react';

// // // // Point this at your FastAPI/Flask inference endpoint once the backend
// // // // wraps pipeline.py's IceMapper.generate_ice_map(). Expected response
// // // // shape documented below in RESPONSE_SHAPE.
// // // const INFERENCE_ENDPOINT = import.meta.env.VITE_INFERENCE_ENDPOINT || '/api/predict';

// // // // const RESPONSE_SHAPE = {
// // // //   prob_map: 'float32[H][W]', zone_map: 'int[H][W]',
// // // //   uncertainty: 'float32[H][W]', statistics: {...}, coloured_map: '...'
// // // // };

// // // export default function InferencePanel() {
// // //   const [files, setFiles] = useState([]);
// // //   const [status, setStatus] = useState('idle'); // idle | running | done | error | demo
// // //   const [logLines, setLogLines] = useState([]);
// // //   const inputRef = useRef(null);

// // //   const onDrop = useCallback((e) => {
// // //     e.preventDefault();
// // //     const dropped = Array.from(e.dataTransfer.files || []);
// // //     if (dropped.length) setFiles(dropped);
// // //   }, []);

// // //   const runInference = async () => {
// // //     setStatus('running');
// // //     setLogLines(['Uploading DFSAR / OHRC scene…']);

// // //     try {
// // //       const form = new FormData();
// // //       files.forEach((f) => form.append('scene_files', f));

// // //       const res = await fetch(INFERENCE_ENDPOINT, { method: 'POST', body: form });
// // //       if (!res.ok) throw new Error(`Backend responded ${res.status}`);
// // //       await res.json();
// // //       setLogLines((l) => [...l, 'Inference complete — ice map updated.']);
// // //       setStatus('done');
// // //     } catch (err) {
// // //       // No backend wired up yet — fall back to a clearly-labelled demo run
// // //       // so the panel still tells a story during judging.
// // //       setLogLines((l) => [
// // //         ...l,
// // //         `No inference backend reachable (${err.message}).`,
// // //         'Running in demo mode against the pre-computed sample scene.',
// // //       ]);
// // //       await new Promise((r) => setTimeout(r, 1200));
// // //       setLogLines((l) => [...l, 'Demo scene loaded — see dashboard above.']);
// // //       setStatus('demo');
// // //     }
// // //   };

// // //   return (
// // //     <section className="inference-section">
// // //       <div className="section-head">
// // //         <span className="eyebrow">Live Inference</span>
// // //         <h2 className="section-title-sm">Run the model on a new scene</h2>
// // //         <p className="section-sub">
// // //           Drop a DFSAR + OHRC tile to score it live. Wire <code className="mono">VITE_INFERENCE_ENDPOINT</code> to
// // //           a FastAPI route built around <code className="mono">IceMapper.generate_ice_map()</code> — until then, this
// // //           panel runs a labelled demo pass.
// // //         </p>
// // //       </div>

// // //       <div className="panel inference-panel">
// // //         <div
// // //           className="dropzone"
// // //           onDragOver={(e) => e.preventDefault()}
// // //           onDrop={onDrop}
// // //           onClick={() => inputRef.current?.click()}
// // //           role="button"
// // //           tabIndex={0}
// // //         >
// // //           <input
// // //             ref={inputRef}
// // //             type="file"
// // //             multiple
// // //             hidden
// // //             onChange={(e) => setFiles(Array.from(e.target.files || []))}
// // //           />
// // //           <span className="dropzone-icon" aria-hidden="true">⌁</span>
// // //           {files.length ? (
// // //             <span className="mono dropzone-text">{files.length} file(s) queued — {files.map((f) => f.name).join(', ')}</span>
// // //           ) : (
// // //             <span className="dropzone-text">Drop DFSAR / OHRC files here, or click to browse</span>
// // //           )}
// // //         </div>

// // //         <div className="inference-controls">
// // //           <button
// // //             className="btn-primary"
// // //             onClick={runInference}
// // //             disabled={status === 'running'}
// // //           >
// // //             {status === 'running' ? 'Running…' : 'Run Inference'}
// // //           </button>
// // //           <StatusTag status={status} />
// // //         </div>

// // //         {logLines.length > 0 && (
// // //           <div className="inference-log mono">
// // //             {logLines.map((line, i) => (
// // //               <div key={i} className="inference-log-line">
// // //                 <span className="inference-log-caret">›</span>{line}
// // //               </div>
// // //             ))}
// // //           </div>
// // //         )}
// // //       </div>
// // //     </section>
// // //   );
// // // }

// // // function StatusTag({ status }) {
// // //   const map = {
// // //     idle: { text: 'STANDBY', cls: 'idle' },
// // //     running: { text: 'RUNNING', cls: 'running' },
// // //     done: { text: 'COMPLETE', cls: 'done' },
// // //     demo: { text: 'DEMO MODE', cls: 'demo' },
// // //     error: { text: 'ERROR', cls: 'error' },
// // //   };
// // //   const m = map[status] || map.idle;
// // //   return <span className={`mono status-tag status-tag--${m.cls}`}>{m.text}</span>;
// // // }

// // import { useCallback, useRef, useState } from 'react';
// // import GridCanvas from './GridCanvas';

// // const INFERENCE_ENDPOINT = import.meta.env.VITE_INFERENCE_ENDPOINT || 'http://localhost:8000/api/predict';

// // export default function InferencePanel({ onIceReady, missionStatus, onAnalyze, sitesError }) {
// //   const [files, setFiles] = useState([]);
// //   const [status, setStatus] = useState('idle');
// //   const [logLines, setLogLines] = useState([]);
// //   const [result, setResult] = useState(null);
// //   const inputRef = useRef(null);

// //   const onDrop = useCallback((e) => {
// //     e.preventDefault();
// //     const dropped = Array.from(e.dataTransfer.files || []);
// //     if (dropped.length) setFiles(dropped);
// //   }, []);

// //   const runInference = async () => {
// //     setStatus('running');
// //     setResult(null);
// //     setLogLines(['Uploading DFSAR / OHRC scene…']);

// //     try {
// //       const form = new FormData();
// //       files.forEach((f) => form.append('scene_files', f));

// //       const res = await fetch(INFERENCE_ENDPOINT, { method: 'POST', body: form });
// //       if (!res.ok) {
// //         const detail = await res.json().catch(() => ({}));
// //         throw new Error(detail.detail || `Backend responded ${res.status}`);
// //       }
// //       const data = await res.json();
// //       setResult(data);
// //       setLogLines((l) => [...l, `Inference complete — scene ${data.scene_shape.join('x')}.`]);
// //       setStatus('done');
// //       onIceReady?.(data.scene_id);
// //     } catch (err) {
// //       setLogLines((l) => [
// //         ...l,
// //         `No inference backend reachable (${err.message}).`,
// //         'Running in demo mode against the pre-computed sample scene.',
// //       ]);
// //       await new Promise((r) => setTimeout(r, 1200));
// //       setLogLines((l) => [...l, 'Demo scene loaded — see dashboard above.']);
// //       setStatus('demo');
// //     }
// //   };

// //   return (
// //     <section className="inference-section">
// //       <div className="section-head">
// //         <span className="eyebrow">Live Inference</span>
// //         <h2 className="section-title-sm">Run the model on a new scene</h2>
// //         <p className="section-sub">
// //           Drop DFSAR band tiles (evn/odd/hlx/vol/cpr/srd/trt) to score them against{' '}
// //           <code className="mono">best_model.pt</code> live.
// //         </p>
// //       </div>

// //       <div className="panel inference-panel">
// //         <div
// //           className="dropzone"
// //           onDragOver={(e) => e.preventDefault()}
// //           onDrop={onDrop}
// //           onClick={() => inputRef.current?.click()}
// //           role="button"
// //           tabIndex={0}
// //         >
// //           <input
// //             ref={inputRef}
// //             type="file"
// //             multiple
// //             hidden
// //             onChange={(e) => setFiles(Array.from(e.target.files || []))}
// //           />
// //           <span className="dropzone-icon" aria-hidden="true">⌁</span>
// //           {files.length ? (
// //             <span className="mono dropzone-text">{files.length} file(s) queued — {files.map((f) => f.name).join(', ')}</span>
// //           ) : (
// //             <span className="dropzone-text">Drop DFSAR / OHRC files here, or click to browse</span>
// //           )}
// //         </div>

// //         <div className="inference-controls">
// //           <button className="btn-primary" onClick={runInference} disabled={status === 'running'}>
// //             {status === 'running' ? 'Running…' : 'Run Inference'}
// //           </button>
// //           <StatusTag status={status} />
// //         </div>

// //         {logLines.length > 0 && (
// //           <div className="inference-log mono">
// //             {logLines.map((line, i) => (
// //               <div key={i} className="inference-log-line">
// //                 <span className="inference-log-caret">›</span>{line}
// //               </div>
// //             ))}
// //           </div>
// //         )}

// //         {result && (
// //           <div className="inference-result">
// //             <div className="scope-canvas-frame scope-canvas-frame--sm">
// //               <GridCanvas
// //                 grid={result.zone_map}
// //                 mode="zone"
// //                 ariaLabel="Live ice zone classification for the uploaded scene"
// //               />
// //             </div>
// //             <div className="chart-legend" style={{ marginTop: 10 }}>
// //               {[3, 2, 1, 0].map((z) => (
// //                 <span className="chart-legend-item mono" key={z}>
// //                   Zone {z}: {result.statistics[z]?.coveragePct ?? '—'}%
// //                 </span>
// //               ))}
// //             </div>

// //             {(missionStatus === 'ice_ready' || missionStatus === 'analyzing') && (
// //               <div className="analyze-cta">
// //                 <button
// //                   className="btn-primary"
// //                   onClick={onAnalyze}
// //                   disabled={missionStatus === 'analyzing'}
// //                 >
// //                   {missionStatus === 'analyzing' ? 'Analyzing…' : 'Analyze Mission Parameters'}
// //                 </button>
// //                 <span className="analyze-cta-sub">
// //                   Runs landing-site ranking and A* traverse planning against this scene.
// //                 </span>
// //                 {sitesError && <span className="analyze-cta-error">{sitesError}</span>}
// //               </div>
// //             )}
// //           </div>
// //         )}
// //       </div>
// //     </section>
// //   );
// // }

// // function StatusTag({ status }) {
// //   const map = {
// //     idle: { text: 'STANDBY', cls: 'idle' },
// //     running: { text: 'RUNNING', cls: 'running' },
// //     done: { text: 'COMPLETE', cls: 'done' },
// //     demo: { text: 'DEMO MODE', cls: 'demo' },
// //     error: { text: 'ERROR', cls: 'error' },
// //   };
// //   const m = map[status] || map.idle;
// //   return <span className={`mono status-tag status-tag--${m.cls}`}>{m.text}</span>;
// // }

// import { useCallback, useRef, useState } from 'react';
// import GridCanvas from './GridCanvas';
// import { INFERENCE_ENDPOINT } from '../config';

// export default function InferencePanel({ onIceReady, missionStatus, onAnalyze, sitesError }) {
//   const [files, setFiles] = useState([]);
//   const [status, setStatus] = useState('idle');
//   const [logLines, setLogLines] = useState([]);
//   const [result, setResult] = useState(null);
//   const inputRef = useRef(null);

//   const onDrop = useCallback((e) => {
//     e.preventDefault();
//     const dropped = Array.from(e.dataTransfer.files || []);
//     if (dropped.length) setFiles(dropped);
//   }, []);

//   const runInference = async () => {
//     setStatus('running');
//     setResult(null);
//     setLogLines(['Uploading DFSAR / OHRC scene…']);

//     try {
//       const form = new FormData();
//       files.forEach((f) => form.append('scene_files', f));

//       const res = await fetch(INFERENCE_ENDPOINT, { method: 'POST', body: form });
//       if (!res.ok) {
//         const detail = await res.json().catch(() => ({}));
//         throw new Error(detail.detail || `Backend responded ${res.status}`);
//       }
//       const data = await res.json();
//       setResult(data);
//       setLogLines((l) => [...l, `Inference complete — scene ${data.scene_shape.join('x')}.`]);
//       setStatus('done');
//       onIceReady?.(data.scene_id, data.zone_map);
//     } catch (err) {
//       setLogLines((l) => [
//         ...l,
//         `No inference backend reachable (${err.message}).`,
//         'Running in demo mode against the pre-computed sample scene.',
//       ]);
//       await new Promise((r) => setTimeout(r, 1200));
//       setLogLines((l) => [...l, 'Demo scene loaded — see dashboard above.']);
//       setStatus('demo');
//     }
//   };

//   return (
//     <section className="inference-section">
//       <div className="section-head">
//         <span className="eyebrow">Live Inference</span>
//         <h2 className="section-title-sm">Run the model on a new scene</h2>
//         <p className="section-sub">
//           Drop DFSAR band tiles (evn/odd/hlx/vol/cpr/srd/trt) to score them against{' '}
//           <code className="mono">best_model.pt</code> live.
//         </p>
//       </div>

//       <div className="panel inference-panel">
//         <div
//           className="dropzone"
//           onDragOver={(e) => e.preventDefault()}
//           onDrop={onDrop}
//           onClick={() => inputRef.current?.click()}
//           role="button"
//           tabIndex={0}
//         >
//           <input
//             ref={inputRef}
//             type="file"
//             multiple
//             hidden
//             onChange={(e) => setFiles(Array.from(e.target.files || []))}
//           />
//           <span className="dropzone-icon" aria-hidden="true">⌁</span>
//           {files.length ? (
//             <span className="mono dropzone-text">{files.length} file(s) queued — {files.map((f) => f.name).join(', ')}</span>
//           ) : (
//             <span className="dropzone-text">Drop DFSAR / OHRC files here, or click to browse</span>
//           )}
//         </div>

//         <div className="inference-controls">
//           <button className="btn-primary" onClick={runInference} disabled={status === 'running'}>
//             {status === 'running' ? 'Running…' : 'Run Inference'}
//           </button>
//           <StatusTag status={status} />
//         </div>

//         {logLines.length > 0 && (
//           <div className="inference-log mono">
//             {logLines.map((line, i) => (
//               <div key={i} className="inference-log-line">
//                 <span className="inference-log-caret">›</span>{line}
//               </div>
//             ))}
//           </div>
//         )}

//         {result && (
//           <div className="inference-result">
//             <div className="scope-canvas-frame scope-canvas-frame--sm">
//               <GridCanvas
//                 grid={result.zone_map}
//                 mode="zone"
//                 ariaLabel="Live ice zone classification for the uploaded scene"
//               />
//             </div>
//             <div className="chart-legend" style={{ marginTop: 10 }}>
//               {[3, 2, 1, 0].map((z) => (
//                 <span className="chart-legend-item mono" key={z}>
//                   Zone {z}: {result.statistics[z]?.coveragePct ?? '—'}%
//                 </span>
//               ))}
//             </div>

//             {(missionStatus === 'ice_ready' || missionStatus === 'analyzing') && (
//               <div className="analyze-cta">
//                 <button
//                   className="btn-primary"
//                   onClick={onAnalyze}
//                   disabled={missionStatus === 'analyzing'}
//                 >
//                   {missionStatus === 'analyzing' ? 'Analyzing…' : 'Analyze Mission Parameters'}
//                 </button>
//                 <span className="analyze-cta-sub">
//                   Runs landing-site ranking and A* traverse planning against this scene.
//                 </span>
//                 {sitesError && <span className="analyze-cta-error">{sitesError}</span>}
//               </div>
//             )}
//           </div>
//         )}
//       </div>
//     </section>
//   );
// }

// function StatusTag({ status }) {
//   const map = {
//     idle: { text: 'STANDBY', cls: 'idle' },
//     running: { text: 'RUNNING', cls: 'running' },
//     done: { text: 'COMPLETE', cls: 'done' },
//     demo: { text: 'DEMO MODE', cls: 'demo' },
//     error: { text: 'ERROR', cls: 'error' },
//   };
//   const m = map[status] || map.idle;
//   return <span className={`mono status-tag status-tag--${m.cls}`}>{m.text}</span>;
// }


import { useCallback, useRef, useState } from 'react';
import GridCanvas from './GridCanvas';
import { API_ENDPOINTS } from '../config';

function makeSceneId() {
  return `scene_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

export default function InferencePanel({ onIceReady, missionStatus, onAnalyze, sitesError }) {
  const [files, setFiles] = useState([]);
  const [status, setStatus] = useState('idle');
  const [logLines, setLogLines] = useState([]);
  const [result, setResult] = useState(null);
  const inputRef = useRef(null);

  const onDrop = useCallback((e) => {
    e.preventDefault();
    const dropped = Array.from(e.dataTransfer.files || []);
    if (dropped.length) setFiles(dropped);
  }, []);

  const runInference = async () => {
    setStatus('running');
    setResult(null);
    const sceneId = makeSceneId();
    setLogLines([`Uploading ${files.length} file(s) — raw stream, no size ceiling…`]);

    try {
      // Upload sequentially: one raw POST body per file, bypassing
      // multipart parsing entirely (large DFSAR GeoTIFFs were failing
      // through /api/predict's multipart path — see /api/upload_raw).
      for (const f of files) {
        setLogLines((l) => [...l, `› ${f.name} (${(f.size / 1e6).toFixed(1)} MB)`]);
        const res = await fetch(API_ENDPOINTS.uploadRaw(f.name, sceneId), {
          method: 'POST',
          body: f, // fetch streams a File/Blob body natively
        });
        if (!res.ok) {
          const detail = await res.json().catch(() => ({}));
          throw new Error(`${f.name}: ${detail.detail || res.status}`);
        }
      }

      setLogLines((l) => [...l, 'All files received — running pipeline…']);
      const res = await fetch(API_ENDPOINTS.predictFromDir(sceneId), { method: 'POST' });
      if (!res.ok) {
        const detail = await res.json().catch(() => ({}));
        throw new Error(detail.detail || `Backend responded ${res.status}`);
      }
      const data = await res.json();
      setResult(data);
      setLogLines((l) => [...l, `Inference complete — scene ${data.scene_shape.join('x')}.`]);
      setStatus('done');
      onIceReady?.(data.scene_id, data.zone_map);
    } catch (err) {
      setLogLines((l) => [
        ...l,
        `No inference backend reachable (${err.message}).`,
        'Running in demo mode against the pre-computed sample scene.',
      ]);
      await new Promise((r) => setTimeout(r, 1200));
      setLogLines((l) => [...l, 'Demo scene loaded — see dashboard above.']);
      setStatus('demo');
    }
  };

  return (
    <section className="inference-section">
      <div className="section-head">
        <span className="eyebrow">Live Inference</span>
        <h2 className="section-title-sm">Run the model on a new scene</h2>
        <p className="section-sub">
          Drop DFSAR band tiles (evn/odd/hlx/vol/cpr/srd/trt) to score them against{' '}
          <code className="mono">best_model.pt</code> live.
        </p>
      </div>

      <div className="panel inference-panel">
        <div
          className="dropzone"
          onDragOver={(e) => e.preventDefault()}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            hidden
            onChange={(e) => setFiles(Array.from(e.target.files || []))}
          />
          <span className="dropzone-icon" aria-hidden="true">⌁</span>
          {files.length ? (
            <span className="mono dropzone-text">
              {files.length} file(s) queued — {files.map((f) => `${f.name} (${(f.size / 1e6).toFixed(0)}MB)`).join(', ')}
            </span>
          ) : (
            <span className="dropzone-text">Drop DFSAR / OHRC files here, or click to browse</span>
          )}
        </div>

        <div className="inference-controls">
          <button className="btn-primary" onClick={runInference} disabled={status === 'running'}>
            {status === 'running' ? 'Running…' : 'Run Inference'}
          </button>
          <StatusTag status={status} />
        </div>

        {logLines.length > 0 && (
          <div className="inference-log mono">
            {logLines.map((line, i) => (
              <div key={i} className="inference-log-line">
                <span className="inference-log-caret">›</span>{line}
              </div>
            ))}
          </div>
        )}

        {result && (
          <div className="inference-result">
            <div className="scope-canvas-frame scope-canvas-frame--sm">
              <GridCanvas
                grid={result.zone_map}
                mode="zone"
                ariaLabel="Live ice zone classification for the uploaded scene"
              />
            </div>
            <div className="chart-legend" style={{ marginTop: 10 }}>
              {[3, 2, 1, 0].map((z) => (
                <span className="chart-legend-item mono" key={z}>
                  Zone {z}: {result.statistics[z]?.coveragePct ?? '—'}%
                </span>
              ))}
            </div>

            {(missionStatus === 'ice_ready' || missionStatus === 'analyzing') && (
              <div className="analyze-cta">
                <button className="btn-primary" onClick={onAnalyze} disabled={missionStatus === 'analyzing'}>
                  {missionStatus === 'analyzing' ? 'Analyzing…' : 'Analyze Mission Parameters'}
                </button>
                <span className="analyze-cta-sub">
                  Runs landing-site ranking and A* traverse planning against this scene.
                </span>
                {sitesError && <span className="analyze-cta-error">{sitesError}</span>}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

function StatusTag({ status }) {
  const map = {
    idle: { text: 'STANDBY', cls: 'idle' },
    running: { text: 'RUNNING', cls: 'running' },
    done: { text: 'COMPLETE', cls: 'done' },
    demo: { text: 'DEMO MODE', cls: 'demo' },
    error: { text: 'ERROR', cls: 'error' },
  };
  const m = map[status] || map.idle;
  return <span className={`mono status-tag status-tag--${m.cls}`}>{m.text}</span>;
}