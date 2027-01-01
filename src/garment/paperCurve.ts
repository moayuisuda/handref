import type { PaperLine as Line } from './draft';

export type XY = [number, number];

export function straight([x, y]: XY, [u, v]: XY): Line {
  return (t) => [x + t * (u - x), y + t * (v - y)];
}

/** 曲线按弧长配对，缝合时各段吃势均匀。 */
export function trace(at: (t: number) => XY) {
  const n = 64;
  const distances = [0];
  let prev = at(0);
  for (let i = 1; i <= n; i++) {
    const p = at(i / n);
    distances.push(distances[i - 1] + Math.hypot(p[0] - prev[0], p[1] - prev[1]));
    prev = p;
  }
  const length = distances[n];
  return {
    length,
    point(t: number) {
      const d = length * t;
      let i = 1;
      while (i < n && distances[i] < d) i++;
      return at((i - 1 + (d - distances[i - 1]) / (distances[i] - distances[i - 1])) / n);
    },
  };
}

export function bezier(a: XY, b: XY, c: XY, d: XY) {
  return trace((t) => {
    const r = 1 - t;
    const at = (i: number) => r ** 3 * a[i] + 3 * r * r * t * b[i] + 3 * r * t * t * c[i] + t ** 3 * d[i];
    return [at(0), at(1)];
  });
}
