export type Severity = "error" | "warning" | "info";

export interface RunSummary {
  id: string;
  name: string;
  steps: number | null;
  created: string | null;
  status: string | null;
  counts: Record<Severity, number>;
  /** false: no findings were saved, so zero counts mean nothing */
  analyzed: boolean;
  parent: string | null;
}

export interface Finding {
  id: string;
  detector: string;
  severity: Severity;
  title: string;
  summary: string;
  step: number | null;
  location: string | null;
  layers: string[];
  evidence: Record<string, unknown>;
  causes: string[];
  fixes: string[];
  confidence: string;
  kind: string | null;
  stat: string | null;
  actions?: { label: string; command: Record<string, unknown> }[];
}

export interface TensorInfo {
  id: number;
  name: string;
  kind: string;
  module_type: string;
  order: number;
  shape: number[];
  dtype: string | null;
  label: string;
}

export interface Series {
  steps: number[];
  values: (number | null)[];
}

export interface RunData {
  meta: Record<string, any>;
  findings: Finding[];
  tensors: TensorInfo[];
  kinds: Record<string, number>;
  scalars: Record<string, Series>;
  events: Record<string, any>[];
  snapshots: number[];
  path: string;
  replays: ReplayInfo[];
  parent: string | null;
  live: LiveInfo | null;
}

export interface SurgeryResult {
  ok: boolean | null;
  id?: string;
  op?: string;
  step?: number;
  message?: string;
  args?: Record<string, unknown>;
}

export interface LiveInfo {
  pid: number;
  step: number;
  age_s: number;
  stop_requested: boolean;
  paused?: boolean;
  active: { id: string; op: string; args: Record<string, unknown>; step: number; message: string }[];
  history: SurgeryResult[];
}

export interface ReplayInfo {
  id: string;
  name: string;
  status: string | null;
  replay: { start: number; stop: number; from_snapshot: number; changes: Record<string, unknown> } | null;
  loss: Series | null;
}

export interface Heatmap {
  tensors: { id: number; name: string; label: string; module_type: string }[];
  steps: number[];
  values: (number | null)[][];
  log: boolean;
}

export interface Hist {
  edges: number[];
  steps: number[];
  counts: number[][];
}

async function get<T>(path: string, params: Record<string, string | number | undefined>): Promise<T> {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined) q.set(k, String(v));
  const r = await fetch(`${path}?${q}`);
  if (r.status === 401)
    throw new Error("Not signed in: open the URL that `neuralsurgeon open` printed (it ends in ?token=...).");
  if (!r.ok) throw new Error(`${path}: ${r.status} ${await r.text()}`);
  return r.json();
}

export const api = {
  runs: () => get<RunSummary[]>("/api/runs", {}),
  run: (id: string) => get<RunData>("/api/run", { id }),
  heatmap: (id: string, kind: string, stat: string, cols: number) =>
    get<Heatmap>("/api/heatmap", { id, kind, stat, cols }),
  series: (id: string, tensor: number, stat: string) => get<Series>("/api/series", { id, tensor, stat }),
  hist: (id: string, tensor: number, step?: number) => get<Hist>("/api/hist", { id, tensor, step }),
  surgery: async (id: string, command: Record<string, unknown>): Promise<SurgeryResult> => {
    const r = await fetch("/api/surgery", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-NeuralSurgeon": "1" },
      body: JSON.stringify({ id, command }),
    });
    const body = await r.json();
    if (!r.ok && body.error) throw new Error(body.error);
    return body as SurgeryResult;
  },
};

export const KIND_LABEL: Record<string, string> = {
  act: "Activations",
  act_grad: "Activation grads",
  grad: "Parameter grads",
  weight: "Weights",
  update: "Updates",
  opt: "Adam state",
};

export const STATS_FOR_KIND: Record<string, string[]> = {
  act: ["rms", "absmax", "mean", "std", "dead_frac", "sat_frac", "frac_zero", "frac_nonfinite"],
  act_grad: ["rms", "absmax", "std", "frac_nonfinite"],
  grad: ["rms", "absmax", "std", "frac_zero", "frac_nonfinite"],
  weight: ["rms", "absmax", "std", "mean", "frac_nonfinite"],
  update: ["update_ratio", "rms", "absmax"],
  opt: ["eps_frac", "rms", "absmax"],
};

export const STAT_LABEL: Record<string, string> = {
  rms: "RMS",
  absmax: "|max|",
  mean: "mean",
  std: "std",
  frac_zero: "fraction zero",
  frac_nonfinite: "fraction NaN/Inf",
  dead_frac: "dead units",
  sat_frac: "saturated",
  update_ratio: "update / weight",
  eps_frac: "eps-dominated",
};

export function fmt(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e4 || a < 1e-3) return v.toExponential(2);
  return Number(v.toPrecision(digits)).toString();
}
