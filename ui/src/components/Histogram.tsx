import type { Hist } from "../api";

// Histogram of log10|x| at one sampled step.
export function Histogram({ hist }: { hist: Hist }) {
  if (!hist.counts.length) return <div className="chart-empty">No histogram sampled for this tensor.</div>;
  const counts = hist.counts[hist.counts.length - 1];
  const total = counts.reduce((a, b) => a + b, 0) || 1;
  const max = Math.max(...counts, 1);
  const w = 600, h = 120, pad = 22;
  const bw = (w - 20) / counts.length;
  return (
    <div className="chart">
      <div className="chart-title">Distribution of |x| at step {hist.steps[hist.steps.length - 1]} (log scale bins)</div>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: h }} preserveAspectRatio="none">
        {counts.map((c, i) => {
          const bh = (c / max) * (h - pad - 6);
          return (
            <rect key={i} x={10 + i * bw + 1} y={h - pad - bh} width={bw - 2} height={bh} className="bar">
              <title>{`1e${hist.edges[i].toFixed(1)} … 1e${hist.edges[i + 1].toFixed(1)}: ${((c / total) * 100).toFixed(1)}%`}</title>
            </rect>
          );
        })}
        {hist.edges.filter((_, i) => i % 4 === 0).map((e, j) => (
          <text key={j} x={10 + j * 4 * bw} y={h - 6} className="axis">1e{e.toFixed(0)}</text>
        ))}
      </svg>
    </div>
  );
}
