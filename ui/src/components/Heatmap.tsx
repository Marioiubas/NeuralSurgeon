import { useEffect, useMemo, useRef, useState } from "react";
import type { Heatmap as HM } from "../api";
import { fmt } from "../api";
import { scale } from "../colors";

interface Props {
  data: HM;
  selected: number | null; // tensor id
  markers: { step: number; color: string }[];
  highlight: string | null; // tensor name to outline
  onSelect: (tensorId: number, step: number) => void;
}

const ROW_H = 14;
const LABEL_W = 180;

// Layer x step heatmap rendered into an ImageData buffer: one pixel per cell,
// scaled up by the browser. Handles thousands of rows/columns without a DOM
// node per cell.
export function Heatmap({ data, selected, markers, highlight, onSelect }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<{ r: number; c: number; x: number; y: number } | null>(null);
  const rows = data.tensors.length;
  const cols = data.steps.length;

  const range = useMemo(() => {
    const vals: number[] = [];
    for (const row of data.values) for (const v of row) if (v !== null && Number.isFinite(v)) vals.push(v);
    if (!vals.length) return { lo: 0, hi: 1 };
    vals.sort((a, b) => a - b);
    // robust range so one outlier doesn't wash out the map
    const lo = vals[Math.floor(vals.length * 0.01)];
    const hi = vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.99))];
    return lo === hi ? { lo: lo - 0.5, hi: hi + 0.5 } : { lo, hi };
  }, [data]);

  useEffect(() => {
    const c = canvas.current;
    if (!c || !rows || !cols) return;
    c.width = cols;
    c.height = rows;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(cols, rows);
    for (let r = 0; r < rows; r++) {
      const row = data.values[r];
      for (let k = 0; k < cols; k++) {
        const v = row[k];
        const o = (r * cols + k) * 4;
        if (v === null || !Number.isFinite(v)) {
          img.data[o] = 28; img.data[o + 1] = 33; img.data[o + 2] = 40; img.data[o + 3] = 255;
          continue;
        }
        const [R, G, B] = scale((v - range.lo) / (range.hi - range.lo));
        img.data[o] = R; img.data[o + 1] = G; img.data[o + 2] = B; img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [data, range, rows, cols]);

  if (!rows || !cols) return <div className="chart-empty">No data recorded for this view.</div>;

  const height = rows * ROW_H;
  const cellAt = (e: React.MouseEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    const c = Math.min(cols - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * cols)));
    const row = Math.min(rows - 1, Math.max(0, Math.floor(((e.clientY - r.top) / r.height) * rows)));
    const w = wrap.current!.getBoundingClientRect();
    return { r: row, c, x: e.clientX - w.left, y: e.clientY - w.top };
  };
  const stepX = (s: number) => {
    let i = 0;
    while (i + 1 < cols && data.steps[i + 1] <= s) i++;
    return ((i + 0.5) / cols) * 100;
  };

  const hv = hover ? data.values[hover.r][hover.c] : null;
  return (
    <div className="heatmap" ref={wrap}>
      <div className="heatmap-labels" style={{ width: LABEL_W }}>
        {data.tensors.map((t) => (
          <div
            key={t.id}
            className={`hm-label ${selected === t.id ? "sel" : ""} ${highlight === t.name ? "hl" : ""}`}
            style={{ height: ROW_H }}
            title={t.label}
            onClick={() => onSelect(t.id, data.steps[cols - 1])}
          >
            {t.label}
          </div>
        ))}
      </div>
      <div className="heatmap-canvas" style={{ height }}>
        <canvas
          ref={canvas}
          style={{ width: "100%", height, imageRendering: "pixelated" }}
          onMouseMove={(e) => setHover(cellAt(e))}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => { const h = cellAt(e); onSelect(data.tensors[h.r].id, data.steps[h.c]); }}
        />
        {markers.map((m, i) => (
          <div key={i} className="hm-marker" style={{ left: `${stepX(m.step)}%`, borderColor: m.color }} />
        ))}
        {data.tensors.map((t, r) =>
          selected === t.id || highlight === t.name ? (
            <div key={t.id} className={`hm-row ${selected === t.id ? "sel" : "hl"}`} style={{ top: r * ROW_H, height: ROW_H }} />
          ) : null,
        )}
      </div>
      {hover && (
        <div className="tooltip" style={{ left: hover.x + 14, top: hover.y + 10 }}>
          <div>{data.tensors[hover.r].label}</div>
          <div>step {data.steps[hover.c]}</div>
          <div><b>{data.log ? (hv === null ? "—" : `${fmt(Math.pow(10, hv))} (1e${hv.toFixed(2)})`) : fmt(hv)}</b></div>
        </div>
      )}
      <div className="hm-legend">
        <span>{data.log ? `1e${range.lo.toFixed(1)}` : fmt(range.lo)}</span>
        <div className="hm-gradient" />
        <span>{data.log ? `1e${range.hi.toFixed(1)}` : fmt(range.hi)}</span>
        <span className="muted"> · gray = not recorded / non-finite</span>
      </div>
    </div>
  );
}
