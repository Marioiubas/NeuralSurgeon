// Perceptually ordered sequential scale (viridis-like), sampled at 9 stops.
const STOPS: [number, number, number][] = [
  [68, 1, 84],
  [72, 40, 120],
  [62, 74, 137],
  [49, 104, 142],
  [38, 130, 142],
  [31, 158, 137],
  [53, 183, 121],
  [109, 205, 89],
  [253, 231, 37],
];

export function scale(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(x));
  const f = x - i;
  const a = STOPS[i];
  const b = STOPS[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

export function cssScale(t: number): string {
  const [r, g, b] = scale(t);
  return `rgb(${r | 0},${g | 0},${b | 0})`;
}

export const SEVERITY_COLOR = {
  error: "#ff6b6b",
  warning: "#f5b83d",
  info: "#6cb6ff",
} as const;
