import { bisect } from '../math/bisect';
import type { Measure, Paper, PaperLine as Line } from './draft';
import type { SleeveSpec, TopSpec } from './garments';

type XY = [number, number];

/** 成衣从中线到侧缝的净尺寸（米）。胸省角以弧度计，闭合后两条省边共用一排布点。 */
export interface ShirtBlock {
  front: number;
  back: number;
  hem: number;
  suppression: number;
  dart: number;
  /** 前肩斜角（弧度）和前袖窿向内挖深的量（米）。 */
  slope: number;
  scoop: number;
}

function straight([x, y]: XY, [u, v]: XY): Line {
  return (t) => [x + t * (u - x), y + t * (v - y)];
}

/** 曲线按弧长配对，缝合时各段吃势均匀。 */
function trace(at: (t: number) => XY) {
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

function bezier(a: XY, b: XY, c: XY, d: XY) {
  return trace((t) => {
    const r = 1 - t;
    const at = (i: number) => r ** 3 * a[i] + 3 * r * r * t * b[i] + 3 * r * t * t * c[i] + t ** 3 * d[i];
    return [at(0), at(1)];
  });
}

/** 一片袖。按前后袖窿总长反求袖山高，肩点按前袖窿长分配，不强置在袖山中心。 */
function sleevePaper({ bicep, end, slack, cuffEase }: SleeveSpec, measure: Measure, front: number, back: number, yoke: number) {
  // 短袖按成衣围度直接收边。长袖另加缝入袖头的收量，收进去的布随重力和屈肘起褶。
  const half = Math.PI * bicep, opening = Math.PI * end + cuffEase / 2;
  const length = measure('underarm-L') + slack;
  const cap = (height: number) => trace((t) => [half * (1 - 2 * t), -height * Math.sin(Math.PI * t) ** 2]);
  const total = front + back + yoke;
  const crown = cap(bisect((height) => cap(height).length - total, 0, total / 2));
  return (s: string, sign: number): Paper => {
    const section = (d: number, span: number): Line => (t) => {
      const [x, y] = crown.point((d + span * t) / total);
      return [sign * x, y];
    };
    return {
      [`armhole-front-${s}`]: section(0, front),
      [`armhole-yoke-${s}`]: section(front + yoke, -yoke),
      [`armhole-back-${s}`]: section(total, -back),
      [`underarm-${s}`]: (t, reverse) => [sign * (reverse ? 1 : -1) * (half + (opening - half) * t), length * t],
      [`sleeve-end-${s}`]: straight([-opening, length], [opening, length]),
    };
  };
}

/** 以门襟直丝为基准画净样。领口、肩缝和育克沿用领座与肩片的缝长，其余尺寸由平面原型给出。 */
export function shirtPattern(spec: TopSpec, block: ShirtBlock, measure: Measure) {
  const { front, back, hem, suppression, dart } = block;
  const edge = spec.closing.width / 2;
  const neck = measure('front-edge-L');
  const rise = spec.hemRise;
  const pit = spec.armhole.depth - spec.hem;
  const side = (width: number, sign: number): Line => (t) =>
    [sign * (hem + (width - hem) * t - 4 * suppression * t * (1 - t)), rise + (pit - rise) * t];
  const hemline = (x: number, width: number, angle: number): Line =>
    trace((t) => [x + width * t, rise * Math.cos(angle * t) ** 2]).point;

  const n = measure('neck-front-L');
  const neckPoint: XY = [edge + 0.82 * n, neck + 0.6 * n];
  const { slope, scoop } = block;
  const seam = measure('shoulder-L');
  const tip: XY = [neckPoint[0] + seam * Math.cos(slope), neckPoint[1] - seam * Math.sin(slope)];
  const shoulder = straight(neckPoint, tip);

  // 从袖窿底剪向胸点外侧，绕省尖转开上边，省量不从门襟扣除。
  const apex: XY = [0.123, pit - 0.03];
  const dx = front - apex[0], dy = pit - apex[1];
  const open: XY = [apex[0] + dx * Math.cos(dart) - dy * Math.sin(dart), apex[1] + dx * Math.sin(dart) + dy * Math.cos(dart)];
  const lower = straight([front, pit], apex), upper = straight(open, apex);
  const scye = bezier(open, [tip[0] - scoop, open[1]], [tip[0] - scoop / 2, tip[1] - 0.065], tip);
  // 两侧各分半幅，育克在肩胛处的弧长比平裁的下片多约 4%。
  const yoke = measure('yoke-seam') * 0.96 / 2;
  // 育克高度参数沿着肩部曲面，后片留出肩胛到腋下的背长。
  const yokeHeight = spec.yoke! - spec.hem + 0.037;
  const rear = bezier([back, pit], [yoke - 0.008, pit], [yoke - 0.014, yokeHeight - 0.06], [yoke, yokeHeight]);
  const sleeve = spec.sleeve && sleevePaper(spec.sleeve, measure, scye.length, rear.length, measure('armhole-yoke-L'));
  const pieces = new Map<string, Paper>();
  const rearPanel: Paper = {
    'hem-back': hemline(-hem, 2 * hem, Math.PI),
    'yoke-seam': straight([-yoke, yokeHeight], [yoke, yokeHeight]),
  };
  pieces.set('back', rearPanel);
  for (const s of ['L', 'R']) {
    const sign = s === 'L' ? 1 : -1;
    const mirror = (line: Line, direction = sign): Line => (t, reverse) => {
      const [x, y] = line(t, reverse);
      return [direction * x, y];
    };
    const height = measure(`front-edge-${s}`);
    const center = straight([sign * edge, 0], [sign * edge, height]);
    const neckLine = bezier(neckPoint, [neckPoint[0] - 0.008, height], [edge + 0.025, height], [edge, height]);
    pieces.set(`front-${s}`, {
      [`side-${s}`]: side(front, sign),
      [`dart-${s}`]: mirror((t, reverse) => (reverse ? upper : lower)(t, reverse)),
      [`armhole-front-${s}`]: mirror(scye.point),
      [`shoulder-${s}`]: mirror(shoulder),
      [`neck-front-${s}`]: mirror(neckLine.point),
      [`front-edge-${s}`]: center,
      [`hem-front-${s}`]: mirror(hemline(hem, edge - hem, Math.PI / 2)),
    });
    pieces.set(`placket-${s}`, {
      [`hem-placket-${s}`]: straight([-sign * edge, 0], [sign * edge, 0]),
      [`front-edge-${s}`]: center,
      [`neck-center-${s}`]: straight([sign * edge, height], [0, height]),
      [`tab-${s}`]: straight([0, height], [-sign * edge, height]),
      [`free-${s}`]: straight([-sign * edge, 0], [-sign * edge, height]),
    });
    rearPanel[`side-${s}`] = side(back, -sign);
    rearPanel[`armhole-back-${s}`] = mirror(rear.point, -sign);
    if (sleeve) pieces.set(`sleeve-${s}`, sleeve(s, sign));
  }
  return pieces;
}
