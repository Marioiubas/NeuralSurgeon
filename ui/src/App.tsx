import { useEffect, useMemo, useState } from "react";
import { api, fmt, KIND_LABEL, STAT_LABEL, STATS_FOR_KIND } from "./api";
import type { Finding, Heatmap as HM, Hist, RunData, RunSummary, Series } from "./api";
import { SEVERITY_COLOR } from "./colors";
import { Findings } from "./components/Findings";
import { Heatmap } from "./components/Heatmap";
import { Histogram } from "./components/Histogram";
import { LineChart } from "./components/LineChart";

const KIND_ORDER = ["act", "act_grad", "grad", "weight", "update", "opt"];

function useHashRun(): [string | null, (id: string) => void] {
  const read = () => new URLSearchParams(location.hash.slice(1)).get("run");
  const [id, setId] = useState<string | null>(read());
  useEffect(() => {
    const on = () => setId(read());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return [id, (v: string) => { location.hash = `run=${encodeURIComponent(v)}`; }];
}

export function App() {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [runId, setRunId] = useHashRun();

  useEffect(() => {
    api.runs().then((r) => {
      setRuns(r);
      if (!runId && r.length) setRunId(r[0].id);
    }).catch((e) => setErr(String(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <span className="logo">◈</span> NeuralSurgeon
        </div>
        <div className="side-title">Runs</div>
        {err && <div className="error">{err}</div>}
        {runs.map((r) => (
          <div key={r.id} className={`run-item ${r.id === runId ? "sel" : ""}`} onClick={() => setRunId(r.id)}>
            <div className="run-name">{r.name}</div>
            <div className="run-meta">
              {r.steps ?? 0} steps
              {r.counts.error > 0 && <span className="badge" style={{ background: SEVERITY_COLOR.error }}>{r.counts.error}</span>}
              {r.counts.warning > 0 && <span className="badge" style={{ background: SEVERITY_COLOR.warning }}>{r.counts.warning}</span>}
              {r.counts.error + r.counts.warning === 0 && <span className="ok">✔</span>}
            </div>
          </div>
        ))}
        {!runs.length && !err && <div className="muted pad">No runs yet. Wrap your training loop in <code>inspect()</code>.</div>}
      </aside>
      <main className="main">{runId ? <RunView key={runId} id={runId} /> : null}</main>
    </div>
  );
}

function RunView({ id }: { id: string }) {
  const [run, setRun] = useState<RunData | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [kind, setKind] = useState("grad");
  const [stat, setStat] = useState("rms");
  const [hm, setHm] = useState<HM | null>(null);
  const [sel, setSel] = useState<{ tensor: number; step: number } | null>(null);
  const [series, setSeries] = useState<Series | null>(null);
  const [hist, setHist] = useState<Hist | null>(null);
  const [active, setActive] = useState<Finding | null>(null);

  useEffect(() => { api.run(id).then(setRun).catch((e) => setErr(String(e))); }, [id]);

  useEffect(() => {
    setHm(null);
    api.heatmap(id, kind, stat, 900).then(setHm).catch((e) => setErr(String(e)));
  }, [id, kind, stat]);

  useEffect(() => {
    if (!sel) return;
    api.series(id, sel.tensor, stat).then(setSeries);
    api.hist(id, sel.tensor, sel.step).then(setHist);
  }, [id, sel, stat]);

  const markers = useMemo(
    () => (run?.findings ?? []).filter((f) => f.step !== null && f.severity !== "info")
      .map((f) => ({ step: f.step as number, color: SEVERITY_COLOR[f.severity] })),
    [run],
  );

  if (err) return <div className="error pad">{err}</div>;
  if (!run) return <div className="muted pad">Loading…</div>;

  const kinds = KIND_ORDER.filter((k) => run.kinds[k]);
  const meta = run.meta;
  const overhead = meta.duration_s ? (100 * meta.hook_time_s) / meta.duration_s : null;
  const selTensor = sel ? run.tensors[sel.tensor] : null;
  const loss = run.scalars["loss"];
  const gn = run.scalars["grad_norm"];

  const showFinding = (f: Finding) => {
    setActive(f);
    if (f.kind && STATS_FOR_KIND[f.kind]) {
      setKind(f.kind);
      setStat(f.stat && STATS_FOR_KIND[f.kind].includes(f.stat) ? f.stat : STATS_FOR_KIND[f.kind][0]);
    }
    const t = run.tensors.find((t) => t.name === f.location && (!f.kind || t.kind === f.kind));
    if (t) setSel({ tensor: t.id, step: f.step ?? meta.steps - 1 });
    document.querySelector(".panel-heatmap")?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  return (
    <div className="run">
      <header className="run-head">
        <div>
          <h1>{meta.name}</h1>
          <div className="muted">
            {meta.model} · {fmt(meta.num_params)} params · {meta.optimizer ?? "no optimizer"} · {meta.steps} steps
            · {meta.created}
            {overhead !== null && ` · recorder time ${overhead.toFixed(1)}% of wall clock`}
          </div>
        </div>
        {meta.status === "error" && <div className="status-err">run ended with {meta.error}</div>}
      </header>

      <div className="grid2">
        <section className="panel">
          <h2>Findings</h2>
          <Findings findings={run.findings} active={active?.id ?? null} onShow={showFinding} />
        </section>
        <section className="panel">
          <h2>Training</h2>
          {loss && <LineChart title="Loss" lines={[{ ...loss, color: "#7cc4ff", label: "loss" }]} markers={markers} cursor={sel?.step} />}
          {gn && <LineChart title="Gradient norm" log lines={[{ ...gn, color: "#c792ea", label: "grad norm" }]} markers={markers} cursor={sel?.step} />}
          {!loss && !gn && <div className="muted">No scalars logged. Use <code>ns.log(loss=loss)</code>.</div>}
        </section>
      </div>

      <Recorder run={run} />

      <section className="panel panel-heatmap">
        <div className="panel-bar">
          <h2>Layers × steps</h2>
          <div className="tabs">
            {kinds.map((k) => (
              <button key={k} className={`tab ${k === kind ? "on" : ""}`}
                onClick={() => { setKind(k); if (!STATS_FOR_KIND[k].includes(stat)) setStat(STATS_FOR_KIND[k][0]); }}>
                {KIND_LABEL[k] ?? k}
              </button>
            ))}
          </div>
          <select value={stat} onChange={(e) => setStat(e.target.value)}>
            {(STATS_FOR_KIND[kind] ?? ["rms"]).map((s) => <option key={s} value={s}>{STAT_LABEL[s] ?? s}</option>)}
          </select>
        </div>
        {hm ? (
          <Heatmap data={hm} selected={sel?.tensor ?? null} markers={markers}
            highlight={active?.location ?? null}
            onSelect={(tensor, step) => setSel({ tensor, step })} />
        ) : <div className="muted">Loading…</div>}
      </section>

      {sel && selTensor && (
        <section className="panel">
          <h2>
            {selTensor.label} <span className="muted">· {KIND_LABEL[selTensor.kind]} · shape [{selTensor.shape.join(", ")}]{selTensor.dtype ? ` · ${selTensor.dtype}` : ""}</span>
          </h2>
          <div className="grid2">
            {series && (
              <LineChart title={`${STAT_LABEL[stat] ?? stat} over training`} log={["rms", "absmax", "std", "update_ratio"].includes(stat)}
                lines={[{ ...series, color: "#7ee787", label: STAT_LABEL[stat] ?? stat }]}
                markers={markers} cursor={sel.step}
                onPick={(step) => setSel({ ...sel, step })} />
            )}
            {hist && <Histogram hist={hist} />}
          </div>
        </section>
      )}
    </div>
  );
}

// Black box and snapshots: what was saved to disk, and how to load it.
function Recorder({ run }: { run: RunData }) {
  const bb = run.events.find((e) => e.type === "blackbox");
  const snaps = run.snapshots;
  if (!bb && !snaps.length) return null;
  return (
    <section className="panel">
      <h2>Saved state</h2>
      <div className="grid2">
        {bb && (
          <div className="saved">
            <div className="saved-title">⏺ Black box: step {bb.step}</div>
            <div className="muted">Inputs of steps {bb.steps.join(", ")} were saved when the run first went non-finite.</div>
            <pre>{`import neuralsurgeon as ns
bb = ns.open("${run.path}").blackbox()
bad = bb["batches"][-1]   # {"step", "args", "kwargs"}`}</pre>
          </div>
        )}
        {snaps.length > 0 && (
          <div className="saved">
            <div className="saved-title">⧉ Snapshots: steps {snaps.join(", ")}</div>
            <div className="muted">Model, optimizer and RNG state. Restoring one reproduces the following steps exactly.</div>
            <pre>{`run = ns.open("${run.path}")
run.load_snapshot(${snaps[snaps.length - 1]}, model=model, optimizers=opt)`}</pre>
          </div>
        )}
      </div>
    </section>
  );
}
