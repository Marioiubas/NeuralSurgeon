import { useMemo, useRef, useState } from "react";
import { fmt } from "../api";

export interface Line {
  steps: number[];
  values: (number | null)[];
  color: string;
  label: string;
}

interface Props {
  lines: Line[];
  height?: number;
  log?: boolean;
  markers?: { step: number; color: string }[];
  cursor?: number | null;
  onPick?: (step: number) => void;
  title?: string;
}

const PAD = { l: 52, r: 12, t: 10, b: 22 };

export function LineChart({ lines, height = 160, log = false, markers = [], cursor, onPick, title }: Props) {
  const ref = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const width = 600; // viewBox width; scales to container

  const dom = useMemo(() => {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const l of lines) {
      l.steps.forEach((s, i) => {
        let v = l.values[i];
        if (v === null || !Number.isFinite(v)) return;
        if (log) {
          if (v <= 0) return;
          v = Math.log10(v);
        }
        x0 = Math.min(x0, s); x1 = Math.max(x1, s);
        y0 = Math.min(y0, v); y1 = Math.max(y1, v);
      });
    }
    if (!Number.isFinite(x0)) return null;
    if (x1 === x0) x1 = x0 + 1;
    if (y1 === y0) { y0 -= 0.5; y1 += 0.5; }
    const pad = (y1 - y0) * 0.06;
    return { x0, x1, y0: y0 - pad, y1: y1 + pad };
  }, [lines, log]);

  if (!dom) return <div className="chart-empty">{title ? `${title}: ` : ""}no data</div>;
  const iw = width - PAD.l - PAD.r;
  const ih = height - PAD.t - PAD.b;
  const sx = (s: number) => PAD.l + ((s - dom.x0) / (dom.x1 - dom.x0)) * iw;
  const sy = (v: number) => PAD.t + (1 - (v - dom.y0) / (dom.y1 - dom.y0)) * ih;
  const tv = (v: number | null) => (v === null || !Number.isFinite(v) ? null : log ? (v > 0 ? Math.log10(v) : null) : v);

  const paths = lines.map((l) => {
    let d = "";
    let pen = false;
    l.steps.forEach((s, i) => {
      const v = tv(l.values[i]);
      if (v === null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${sx(s).toFixed(1)},${sy(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  });

  const yticks = 4;
  const span = Math.abs(dom.y1 - dom.y0) / yticks;
  const mag = Math.max(Math.abs(dom.y0), Math.abs(dom.y1)) || 1;
  const tickDigits = Math.min(8, Math.max(2, Math.ceil(Math.log10(mag / span)) + 1));
  const ticks = Array.from({ length: yticks + 1 }, (_, i) => dom.y0 + ((dom.y1 - dom.y0) * i) / yticks);

  const stepAt = (clientX: number) => {
    const r = ref.current!.getBoundingClientRect();
    const x = ((clientX - r.left) / r.width) * width;
    return Math.round(dom.x0 + ((x - PAD.l) / iw) * (dom.x1 - dom.x0));
  };

  const hv = hover !== null ? lines.map((l) => {
    let best = -1, bd = Infinity;
    l.steps.forEach((s, i) => { const d = Math.abs(s - hover); if (d < bd) { bd = d; best = i; } });
    return best >= 0 ? { label: l.label, color: l.color, step: l.steps[best], v: l.values[best] } : null;
  }) : [];

  return (
    <div className="chart">
      {title && <div className="chart-title">{title}{log ? " (log)" : ""}</div>}
      <svg
        ref={ref}
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        style={{ width: "100%", height }}
        onMouseMove={(e) => setHover(stepAt(e.clientX))}
        onMouseLeave={() => setHover(null)}
        onClick={(e) => onPick?.(stepAt(e.clientX))}
      >
        {ticks.map((t, i) => (
          <g key={i}>
            <line x1={PAD.l} x2={width - PAD.r} y1={sy(t)} y2={sy(t)} className="grid" />
            <text x={PAD.l - 6} y={sy(t) + 3} className="axis" textAnchor="end">
              {log ? `1e${t.toFixed(1)}` : fmt(t, tickDigits)}
            </text>
          </g>
        ))}
        <text x={PAD.l} y={height - 6} className="axis">{dom.x0}</text>
        <text x={width - PAD.r} y={height - 6} className="axis" textAnchor="end">{dom.x1}</text>
        {markers.map((m, i) => (
          <line key={i} x1={sx(m.step)} x2={sx(m.step)} y1={PAD.t} y2={PAD.t + ih} stroke={m.color} strokeDasharray="3 3" />
        ))}
        {cursor !== null && cursor !== undefined && (
          <line x1={sx(cursor)} x2={sx(cursor)} y1={PAD.t} y2={PAD.t + ih} className="cursor" />
        )}
        {paths.map((d, i) => (
          <path key={i} d={d} fill="none" stroke={lines[i].color} strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
        ))}
        {hover !== null && hover >= dom.x0 && hover <= dom.x1 && (
          <line x1={sx(hover)} x2={sx(hover)} y1={PAD.t} y2={PAD.t + ih} className="hover" />
        )}
      </svg>
      {hover !== null && hv.some(Boolean) && (
        <div className="chart-readout">
          {hv.map((h, i) => h && (
            <span key={i} style={{ color: h.color }}>{h.label} @ {h.step}: {fmt(h.v)}</span>
          ))}
        </div>
      )}
    </div>
  );
}
