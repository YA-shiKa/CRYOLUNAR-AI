import { useEffect, useRef } from 'react';

/**
 * Renders a 2D numeric grid to a <canvas>, either as a probability
 * heatmap (cyan ramp) or a discrete zone map (locked to the backend's
 * ZONE_COLOURS_RGB so on-screen colour always matches the pipeline's
 * own classification, not an arbitrary palette).
 */
const ZONE_RGB = {
  0: [31, 36, 56],
  1: [52, 104, 217],
  2: [242, 193, 78],
  3: [53, 224, 138],
};

function lerp(a, b, t) { return a + (b - a) * t; }

function probToRGB(p) {
  // dark void -> deep teal -> phosphor cyan -> warm white core
  const stops = [
    [9, 12, 18],
    [18, 60, 74],
    [42, 138, 150],
    [79, 216, 232],
    [214, 250, 255],
  ];
  const t = Math.min(0.999, Math.max(0, p)) * (stops.length - 1);
  const i = Math.floor(t);
  const f = t - i;
  const a = stops[i], b = stops[Math.min(i + 1, stops.length - 1)];
  return [lerp(a[0], b[0], f), lerp(a[1], b[1], f), lerp(a[2], b[2], f)];
}

export default function GridCanvas({ grid, mode = 'prob', overlayPoints = [], className, ariaLabel }) {
  const ref = useRef(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !grid?.length) return;
    const size = grid.length;
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(size, size);

    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const v = grid[y][x];
        const rgb = mode === 'zone' ? ZONE_RGB[v] : probToRGB(v);
        const idx = (y * size + x) * 4;
        img.data[idx] = rgb[0];
        img.data[idx + 1] = rgb[1];
        img.data[idx + 2] = rgb[2];
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [grid, mode]);

  return (
    <div className={`grid-canvas-wrap ${className || ''}`} role="img" aria-label={ariaLabel || 'Data grid'}>
      <canvas ref={ref} className="grid-canvas" />
      {overlayPoints.length > 0 && (
        <svg className="grid-canvas-overlay" viewBox={`0 0 ${grid.length} ${grid.length}`} preserveAspectRatio="none">
          <polyline
            points={overlayPoints.map((p) => `${p.x},${p.y}`).join(' ')}
            fill="none"
            stroke="#f2a93b"
            strokeWidth="0.5"
            strokeDasharray="1.2 0.8"
            vectorEffect="non-scaling-stroke"
          />
          {overlayPoints.map((p, i) => (
            <circle
              key={i}
              cx={p.x}
              cy={p.y}
              r={p.kind === 'waypoint' ? 0.5 : 1.1}
              fill={p.kind === 'waypoint' ? '#f2a93b' : '#fff'}
              stroke={p.kind !== 'waypoint' ? '#f2a93b' : 'none'}
              strokeWidth="0.3"
            />
          ))}
        </svg>
      )}
    </div>
  );
}
