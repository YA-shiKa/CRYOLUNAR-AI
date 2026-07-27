import { useEffect, useState } from 'react';
import { missionMeta } from '../data/sampleData';

export default function HUDBar() {
  const [time, setTime] = useState(new Date());
  useEffect(() => {
    const t = setInterval(() => setTime(new Date()), 1000);
    return () => clearInterval(t);
  }, []);

  const utc = time.toUTCString().split(' ')[4];

  return (
    <div className="hud-bar">
      <div className="hud-left">
        <div className="hud-mark">
          <span className="hud-mark-ring" />
          <span className="mono hud-mark-text">CL</span>
        </div>
        <div className="hud-title-block">
          <span className="mono hud-title">CRYOLUNAR&nbsp;AI</span>
          <span className="hud-subtitle">Subsurface Ice Detection Console</span>
        </div>
      </div>
      <div className="hud-right">
        <HudPill label="DFSAR LINK" status="ok" />
        <HudPill label="MODEL" status="ok" text="LOADED" />
        <div className="hud-clock mono">
          <span className="hud-clock-dot" />
          {utc} UTC
        </div>
      </div>
    </div>
  );
}

function HudPill({ label, status, text }) {
  return (
    <div className={`hud-pill hud-pill--${status}`}>
      <span className="hud-pill-dot" />
      <span className="mono hud-pill-label">{label}</span>
      <span className="mono hud-pill-text">{text || 'NOMINAL'}</span>
    </div>
  );
}
