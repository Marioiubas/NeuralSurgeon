import { useMemo, useState } from "react";
import { api } from "../api";
import type { RunData, SurgeryResult } from "../api";

type Field = "value" | "params" | "max_norm" | "module" | "steps";

const OPS: { op: string; label: string; fields: Field[]; help: string }[] = [
  { op: "lr", label: "Set learning rate", fields: ["value"], help: "Sets lr in every param group. An LR scheduler may overwrite it; use 'Scale updates' to compose with one." },
  { op: "lr_scale", label: "Scale updates", fields: ["value", "params"], help: "Multiplies the update of the selected parameters: a per-layer learning rate that works with any optimizer." },
  { op: "freeze", label: "Freeze", fields: ["params"], help: "The selected parameters stop changing." },
  { op: "unfreeze", label: "Unfreeze", fields: ["params"], help: "Undoes the freezes that cover the selected parameters." },
  { op: "clip", label: "Clip gradients", fields: ["max_norm", "params"], help: "Clips the gradient norm of the selected parameters before each step." },
  { op: "weight_decay", label: "Set weight decay", fields: ["value"], help: "Sets weight_decay in every param group." },
  { op: "reinit_dead", label: "Revive dead units", fields: ["module"], help: "Units of this activation that are dead on the next batch get fresh incoming weights and zero outgoing weights (ReDo); the network's output does not change." },
  { op: "fp32", label: "Run layer in fp32", fields: ["module"], help: "Disables autocast for this module." },
  { op: "capture", label: "Capture everything", fields: ["steps"], help: "Records histograms, weights and updates every step for a while." },
  { op: "snapshot", label: "Snapshot now", fields: [], help: "Saves model, optimizer and RNG state; replay can start here." },
  { op: "stop", label: "Snapshot and stop", fields: [], help: "Saves a snapshot and ends training cleanly at the next step boundary." },
];

const PLACEHOLDER: Record<Field, string> = {
  value: "e.g. 0.1",
  params: "all, or names: layer1, head.*",
  max_norm: "e.g. 1.0",
  module: "activation module, e.g. mlp.act",
  steps: "20",
};

export function Surgery({ id, run, onChanged }: { id: string; run: RunData; onChanged: () => void }) {
  const [op, setOp] = useState("lr_scale");
  const [vals, setVals] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [last, setLast] = useState<SurgeryResult | null>(null);
  const live = run.live;
  const spec = OPS.find((o) => o.op === op)!;

  const modules = useMemo(() => Array.from(new Set(run.tensors.filter((t) => t.kind === "act" && !t.name.startsWith("<")).map((t) => t.name))), [run]);
  const params = useMemo(() => {
    const names = run.tensors.filter((t) => t.kind === "grad" || t.kind === "weight").map((t) => t.name);
    const prefixes = names.flatMap((n) => n.split(".").slice(0, -1).map((_, i, a) => a.slice(0, i + 1).join(".")));
    return Array.from(new Set([...prefixes, ...names]));
  }, [run]);

  const timeline = run.events.filter((e) => e.type === "surgery");

  const send = async (command: Record<string, unknown>) => {
    setBusy(true);
    try {
      const r = await api.surgery(id, command);
      setLast(r);
      onChanged();
    } catch (e) {
      setLast({ ok: false, message: String(e) });
    } finally {
      setBusy(false);
    }
  };

  const submit = () => {
    const cmd: Record<string, unknown> = { op };
    for (const f of spec.fields) {
      const v = (vals[f] ?? "").trim();
      if (!v) continue;
      if (f === "params") cmd.params = v.split(",").map((x) => x.trim()).filter(Boolean);
      else if (f === "module") cmd.module = v;
      else cmd[f] = Number(v);
    }
    if (op === "stop" && !confirm("Save a snapshot and stop this training run?")) return;
    send(cmd);
  };

  return (
    <section className="panel surgery">
      <h2>
        Surgery {live && <span className={`live-badge ${live.paused ? "paused" : ""}`}>{live.paused ? "❚❚ paused" : "● live"} · step {live.step}</span>}
        {live && (
          <button className="sg-pause" disabled={busy} onClick={() => send({ op: live.paused ? "resume" : "pause" })}
                  title={live.paused ? "Continue training" : "Hold training at the next step boundary; commands still apply"}>
            {live.paused ? "▶ Resume" : "❚❚ Pause"}
          </button>
        )}
      </h2>
      {live ? (
        <div className="grid2">
          <div>
            <div className="sg-form">
              <select value={op} onChange={(e) => setOp(e.target.value)}>
                {OPS.map((o) => <option key={o.op} value={o.op}>{o.label}</option>)}
              </select>
              {spec.fields.map((f) => (
                <input key={f} placeholder={`${f}: ${PLACEHOLDER[f]}`} value={vals[f] ?? ""}
                       list={f === "params" ? "sg-params" : f === "module" ? "sg-modules" : undefined}
                       onChange={(e) => setVals({ ...vals, [f]: e.target.value })}
                       onKeyDown={(e) => e.key === "Enter" && submit()} />
              ))}
              <button disabled={busy} onClick={submit} className={op === "stop" ? "danger" : ""}>{busy ? "…" : "Apply"}</button>
            </div>
            <datalist id="sg-params">{params.map((p) => <option key={p} value={p} />)}</datalist>
            <datalist id="sg-modules">{modules.map((m) => <option key={m} value={m} />)}</datalist>
            <div className="muted small">{spec.help} Applied at the next step boundary and logged, so replays stay exact.</div>
            {last && (
              <div className={`sg-result ${last.ok ? "ok" : last.ok === false ? "bad" : ""}`}>
                {last.ok ? "✔" : last.ok === false ? "✘" : "…"} {last.id ? `${last.id} ` : ""}{last.message}
                {last.step !== undefined && <span className="muted"> (from step {last.step})</span>}
              </div>
            )}
          </div>
          <div>
            <div className="side-title">Active</div>
            {live.active.length === 0 && <div className="muted small">No active interventions.</div>}
            {live.active.map((a) => (
              <div key={a.id} className="sg-active">
                <code>{a.id}</code> <b>{a.op}</b> <span className="muted">{a.message} · since step {a.step}</span>
                <button className="link" disabled={busy} onClick={() => send({ op: "undo", id: a.id })}>undo</button>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <div className="muted small">
          This run is not running. Interventions can be sent to a running run from here, or with{" "}
          <code>neuralsurgeon surgery &lt;run&gt; &lt;op&gt; key=value</code>.
        </div>
      )}
      {timeline.length > 0 && (
        <>
          <div className="side-title">Timeline</div>
          <table className="replays">
            <tbody>
              {timeline.map((e, i) => (
                <tr key={i} className={e.ok ? "" : "failed"}>
                  <td>step {e.step}</td>
                  <td><code>{e.id ?? ""}</code></td>
                  <td><b>{e.op}</b>{e.replayed ? <span className="muted"> (replayed)</span> : null}</td>
                  <td>{e.ok ? "" : "✘ "}{e.message}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </section>
  );
}
