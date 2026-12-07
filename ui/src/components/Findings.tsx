import { useState } from "react";
import type { Finding } from "../api";
import { SEVERITY_COLOR } from "../colors";

const ICON = { error: "✖", warning: "⚠", info: "ℹ" };

interface Props {
  findings: Finding[];
  active: string | null;
  onShow: (f: Finding) => void;
  /** set while the run is live: runs a surgery command */
  onAction?: (command: Record<string, unknown>) => Promise<string>;
}

export function Findings({ findings, active, onShow, live, onAction }: Props & { live?: boolean }) {
  if (!findings.length) {
    return (
      <div className="finding healthy">
        <div className="finding-title">✔ No problems found{live ? " so far" : ""}</div>
        <div className="finding-summary">{live
          ? "The detectors re-run on this live run as new data arrives."
          : "Every detector ran on this run and none of them fired."}</div>
      </div>
    );
  }
  return (
    <div className="findings">
      {findings.map((f) => (
        <FindingCard key={f.id} f={f} active={active === f.id} onShow={() => onShow(f)} onAction={onAction} />
      ))}
    </div>
  );
}

function FindingCard({ f, active, onShow, onAction }: {
  f: Finding; active: boolean; onShow: () => void; onAction?: Props["onAction"];
}) {
  const [open, setOpen] = useState(f.severity === "error");
  const [done, setDone] = useState<string | null>(null);
  const actions = onAction ? (f.actions ?? []) : [];
  const color = SEVERITY_COLOR[f.severity];
  return (
    <div className={`finding ${active ? "active" : ""}`} style={{ borderLeftColor: color }}>
      <div className="finding-head" onClick={() => setOpen(!open)}>
        <span style={{ color }}>{ICON[f.severity]}</span>
        <span className="finding-title">{f.title}</span>
        <span className="chev">{open ? "▾" : "▸"}</span>
      </div>
      <div className="chips">
        <span className="chip">{f.detector.replace(/_/g, " ")}</span>
        {f.step !== null && <span className="chip">step {f.step}</span>}
        {f.location && <span className="chip mono">{f.location}</span>}
        {f.confidence !== "high" && <span className="chip">{f.confidence} confidence</span>}
      </div>
      {open && (
        <div className="finding-body">
          {f.summary && <p className="finding-summary">{f.summary}</p>}
          {f.causes.length > 0 && (
            <>
              <div className="sub">Likely causes</div>
              <ol>{f.causes.map((c, i) => <li key={i}>{c}</li>)}</ol>
            </>
          )}
          {f.fixes.length > 0 && (
            <>
              <div className="sub">Try</div>
              <ul>{f.fixes.map((c, i) => <li key={i}>{c}</li>)}</ul>
            </>
          )}
          {f.layers.length > 0 && (
            <div className="also">Also affected: {f.layers.slice(0, 8).join(", ")}{f.layers.length > 8 ? " …" : ""}</div>
          )}
          <div className="finding-actions">
            <button className="btn" onClick={onShow}>Show in heatmap</button>
            {actions.map((a, i) => (
              <button key={i} className="btn act" title="Applied to the running training at the next step"
                      onClick={async () => setDone(await onAction!(a.command))}>⚕ {a.label}</button>
            ))}
          </div>
          {done && <div className="sg-result">{done}</div>}
        </div>
      )}
    </div>
  );
}
