import { pipelineStages } from '../data/sampleData';

export default function PipelineStrip() {
  return (
    <section className="pipeline-strip">
      <div className="pipeline-strip-head">
        <span className="eyebrow">Pipeline</span>
        <h2 className="section-title-sm">Eight stages, one scene in</h2>
      </div>
      <div className="pipeline-track">
        {pipelineStages.map((s, i) => (
          <div className="pipeline-node" key={s.key}>
            <div className="pipeline-node-inner">
              <span className="mono pipeline-node-n">{s.n}</span>
              <span className="pipeline-node-label">{s.label}</span>
              <span className="pipeline-node-detail">{s.detail}</span>
            </div>
            {i < pipelineStages.length - 1 && <span className="pipeline-connector" aria-hidden="true" />}
          </div>
        ))}
      </div>
    </section>
  );
}
