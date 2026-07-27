import {
  PieChart, Pie, Cell, ResponsiveContainer, Tooltip,
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  RadarChart, PolarGrid, PolarAngleAxis, Radar,
} from 'recharts';
import { zoneStatistics, ZONE_META, trainingHistory, landingSites } from '../data/sampleData';

const pieData = [3, 2, 1, 0].map((z) => ({
  name: ZONE_META[z].label,
  value: zoneStatistics[z].coveragePct,
  color: ZONE_META[z].color,
}));

const radarData = ['iceScore', 'slopeScore', 'hazardScore', 'commsScore'].map((key) => {
  const labels = { iceScore: 'Ice', slopeScore: 'Slope', hazardScore: 'Hazard', commsScore: 'Comms' };
  const entry = { criterion: labels[key] };
  landingSites.slice(0, 3).forEach((s) => { entry[s.id] = s[key]; });
  return entry;
});

const RADAR_COLORS = ['#4fd8e8', '#f2a93b', '#35e08a'];

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip mono">
      {label !== undefined && <div className="chart-tooltip-label">{label}</div>}
      {payload.map((p, i) => (
        <div key={i} style={{ color: p.color || p.stroke || p.fill }}>
          {p.name}: {typeof p.value === 'number' ? p.value.toFixed(3) : p.value}
        </div>
      ))}
    </div>
  );
}

export default function ChartsPanel() {
  return (
    <section className="charts-section">
      <div className="section-head">
        <span className="eyebrow">Analytics</span>
        <h2 className="section-title-sm">The numbers behind the map</h2>
      </div>
      <div className="charts-grid">
        <div className="panel chart-card">
          <span className="chart-card-title">Zone coverage</span>
          <ResponsiveContainer width="100%" height={220}>
            <PieChart>
              <Pie data={pieData} dataKey="value" nameKey="name" innerRadius={52} outerRadius={80} paddingAngle={2} stroke="none">
                {pieData.map((d, i) => <Cell key={i} fill={d.color} />)}
              </Pie>
              <Tooltip content={<ChartTooltip />} />
            </PieChart>
          </ResponsiveContainer>
          <div className="chart-legend">
            {pieData.map((d) => (
              <span className="chart-legend-item mono" key={d.name}>
                <span className="chart-legend-dot" style={{ background: d.color }} />{d.name.split('—')[0].trim()}
              </span>
            ))}
          </div>
        </div>

        <div className="panel chart-card">
          <span className="chart-card-title">Training convergence</span>
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={trainingHistory} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
              <CartesianGrid stroke="var(--border-hairline)" strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="epoch" tick={{ fill: 'var(--text-dim)', fontSize: 10 }} tickLine={false} axisLine={{ stroke: 'var(--border-hairline)' }} />
              <YAxis tick={{ fill: 'var(--text-dim)', fontSize: 10 }} tickLine={false} axisLine={false} />
              <Tooltip content={<ChartTooltip />} />
              <Line type="monotone" dataKey="train_loss" name="Train loss" stroke="#93a0b4" dot={false} strokeWidth={1.5} />
              <Line type="monotone" dataKey="val_loss" name="Val loss" stroke="#4fd8e8" dot={false} strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="panel chart-card">
          <span className="chart-card-title">Top-3 site criteria</span>
          <ResponsiveContainer width="100%" height={220}>
            <RadarChart data={radarData} outerRadius={78}>
              <PolarGrid stroke="var(--border-hairline)" />
              <PolarAngleAxis dataKey="criterion" tick={{ fill: 'var(--text-secondary)', fontSize: 11 }} />
              {landingSites.slice(0, 3).map((s, i) => (
                <Radar key={s.id} name={s.name} dataKey={s.id} stroke={RADAR_COLORS[i]} fill={RADAR_COLORS[i]} fillOpacity={0.12} strokeWidth={1.5} />
              ))}
              <Tooltip content={<ChartTooltip />} />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  );
}
