/** 二分求 f 的零点：f(lo)、f(hi) 异号 */
export function bisect(f: (t: number) => number, lo: number, hi: number): number {
  const flo = f(lo), fhi = f(hi);
  if (flo * fhi > 0) throw new Error(`打版：区间 [${lo.toFixed(3)}, ${hi.toFixed(3)}] 内没有交点（${flo.toFixed(4)}, ${fhi.toFixed(4)}）`);
  let a = lo, b = hi, fa = flo;
  for (let k = 0; k < 40; k++) {
    const m = (a + b) / 2;
    const fm = f(m);
    if (fm * fa > 0) [a, fa] = [m, fm];
    else b = m;
  }
  return (a + b) / 2;
}
