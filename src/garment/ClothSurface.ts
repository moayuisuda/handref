import { Vector3 } from 'three';
import { normalGroups, normalRegions } from '../math/normalGroups';
import { vertexNormals } from '../math/normals';
import { refine, subdivision, type Subdivision } from '../math/subdivide';
import type { BodyShape } from '../torso/bodyShape';
import { refineSkin, type SkinWeights } from '../torso/skinning';
import { BOARD } from '../torso/stool';
import type { Cut, CutOutline, Quilting } from './cut';
import { Headroom } from './Headroom';
import type { GarmentMesh } from './pattern';

/** 曲面离人台至少这么远（米）：恰好在表面上时两者交替遮挡 */
const CLEARANCE = 5e-4;
/** 落在人台里的点最多推几步 */
const CLEAR_STEPS = 4;
/** 鼓起的布在缝线旁收平的宽度（米） */
const SEAM_TAPER = 0.035;
/** 鼓起的高度不超过内切球半径的这一比例：半径只量到网格的顶点，顶点之间的布可能更近 */
const ROOM_SHARE = 0.6;
/** 布料顶点处鼓起的最大高度超过内切球半径的这一比例，周围的曲面才细量：低于它时鼓起的高度几乎不受影响 */
const ROOMY = 0.3;
const slope = new Vector3();

/**
 * 显示用的衣服曲面：模拟的网格 Loop 细分一次，褶子的轮廓圆顺、没有网格的折线；
 * 羽绒服各点再沿法线鼓起（绗线之间的充绒），折进去、外面有别的布挡着的地方少鼓一些（见 Headroom）。裁片图上的 UV 同步细分，两者的三角形一一对应。
 */
export class ClothSurface {
  /** 细分后的裁片：顶点对应到细分后的布料顶点；原来的裁片顶点序号不变，折痕上的点两侧各有一个 */
  readonly cut: Cut;
  /** 裁片各顶点用哪一条法线；除了折痕上的点，就是它对应的布料顶点的那一条 */
  readonly normalOf: Uint32Array;
  private readonly loop;
  private readonly folded: FoldedSurface | null;
  /** 充绒；不鼓起的衣服为 null */
  private readonly filling: Filling | null;
  private readonly normalIndex: Uint32Array;
  /** 细分后的布料顶点，缝线两侧共用（法线在缝线处连续，在折痕处断开） */
  readonly positions: Float32Array<ArrayBuffer>;
  readonly normals: Float32Array<ArrayBuffer>;
  /** 各点的蒙皮（版型姿态绑定） */
  readonly skin: SkinWeights;
  private readonly clothIndex: Uint32Array;
  /** 薄布细分前用来补偿收缩的临时数组。充绒的基面不做外推。 */
  private readonly spread: Float32Array<ArrayBuffer> | null;

  constructor({ index, positions, cell, cut, panel, folds, sheet, joints, weights, fasteners }: GarmentMesh, private readonly thickness: number) {
    // 缝线（两侧三角形在裁片上不共用顶点）与熨出的折痕作硬边，线的走向不被两侧的网格带弯
    const count = positions.length / 3;
    const edge = (a: number, b: number) => Math.min(a, b) * count + Math.max(a, b);
    const pressed = new Set(folds.filter(({ angle }) => angle !== 0).map(({ a, b }) => edge(a, b)));
    // 复用细分建边时的邻接关系。i、j 是公共边同一端点在两侧三角形中的角。
    const hinges: number[] = [];
    const next = (i: number) => i % 3 === 2 ? i - 2 : i + 1;
    const hard = (i: number, j: number) => {
      const a = index[i], b = index[next(i)];
      if (pressed.size) hinges.push(a, b, index[next(next(i))], index[next(j)]);
      return cut.index[i] !== cut.index[j] || pressed.has(edge(a, b));
    };
    // 保留两层布的实际扣合位置，避免平滑时把已压紧的扣点再次分开。
    const anchors = new Set(fasteners.flatMap(({ center, button }) => [center, button]));
    this.loop = subdivision(index, count, { hard, fixed: (v) => anchors.has(v) });
    this.folded = hinges.length ? new FoldedSurface(count, this.loop, Uint32Array.from(hinges)) : null;
    const { start } = this.loop;
    // UV 用同样的规则细分：曲面上的点移到哪里，UV 就跟到哪里，画在裁片上的线不会抖
    const flat = subdivision(cut.index, cut.vertex.length, { fixed: (v) => start[cut.vertex[v] + 1] - start[cut.vertex[v]] === 1 });
    // 细分后的折痕：原来的一段以中点分成两段，中点排在原来的顶点之后
    const whole = new Map<number, number>();
    this.loop.index.forEach((v, corner) => {
      // 第 4t 到 4t + 2 个小三角形各占原三角形的一个角，第二、三个顶点是两条边的中点
      if (corner % 12 >= 9 || corner % 3 !== 1) return;
      const t = Math.floor(corner / 12) * 3, k = Math.floor((corner % 12) / 3);
      whole.set(v, edge(index[t + k], index[t + ((k + 1) % 3)]));
    });
    const creased = (a: number, b: number) => Math.min(a, b) < count && pressed.has(whole.get(Math.max(a, b))!);
    const groups = normalGroups(this.loop.index, this.loop.count, creased);
    this.normalIndex = groups.index;
    // 充绒从平滑基面沿法线增厚。提前外推会让紧折处的基面越过相邻布层，增厚时会放大相交。
    // 基面与裁片坐标使用同样的细分规则，绗线跟随布面。
    this.spread = sheet.quilting ? null : new Float32Array(positions.length);
    const uv = refineSurface(flat, cut.uv, 2, this.spread && new Float32Array(cut.uv.length));
    const split = splitCut({ index: flat.index, uv }, this.loop.index, groups.index);
    this.cut = split.cut;
    this.normalOf = split.normalOf;
    this.filling = sheet.quilting && {
      loft: sheet.quilting.puff,
      curvature: new Float32Array(this.loop.count),
      height: quiltHeight(this.cut, this.loop.count, panel, sheet.outlines, sheet.quilting),
      normals: new Float32Array(positions.length),
      coarse: new Headroom(positions.length / 3, sheet.quilting.puff, cell),
      fine: new Headroom(this.loop.count, sheet.quilting.puff, cell / 2),
    };
    this.skin = refineSkin(this.loop, { joints, weights });
    this.clothIndex = index;
    this.positions = new Float32Array(this.loop.count * 3);
    this.normals = new Float32Array(groups.count * 3);
  }

  /** 一个细分顶点随哪些布料顶点移动，以及各自的权重。 */
  influences(v: number, add: (vertex: number, weight: number) => void): void {
    const { start, source, weight } = this.loop;
    // 抓取也按显示时的线性/光顺比例分配，已折回的边不再带动对面的布点。
    const blend = this.folded?.smooth[v] ?? 1;
    if (this.folded && blend < 1) {
      if (v < this.folded.coarseCount) add(v, 1 - blend);
      else {
        add(source[start[v]], (1 - blend) / 2);
        add(source[start[v] + 1], (1 - blend) / 2);
      }
    }
    if (blend === 0) return;
    for (let k = start[v]; k < start[v + 1]; k++) add(source[k], weight[k] * blend);
  }

  get index(): Uint32Array {
    return this.loop.index;
  }

  /**
   * 线稿的折面编号。沿法线连续的三角形分组，普通裁片缝两侧仍属于同一面。
   * 只在穿衣时算一次，布料变形、两层贴合都不会改变折面的归属。
   */
  foldIds(firstId: number): Float32Array {
    const count = this.normals.length / 3;
    if (count === this.loop.count) return new Float32Array();
    const regions = normalRegions(this.normalIndex, count);
    // 西裤的熨线止于大腿，两侧绕过端点仍连通。在发生法线分裂的点两侧各偏半级，
    // 向面内平滑回到原编号，不把熨线延长到腰头。
    const ids = Float32Array.from(regions);
    this.normalOf.forEach((n, i) => {
      const v = this.cut.vertex[i];
      if (n !== v && regions[n] === regions[v]) {
        ids[v] = regions[v] - 0.5;
        ids[n] = regions[n] + 0.5;
      }
    });
    return Float32Array.from(this.normalOf, (n) => firstId + ids[n]);
  }

  /** 布料的点都在人台外面，但网格的边跨过圆的手臂时中间会陷进去：细分出的点落在人台里的，沿最近的方向移到表面 */
  private clearBody(body: BodyShape, touching: Uint32Array): void {
    const { loop, positions: x } = this;
    for (let v = 0; v < loop.count; v++) {
      // 夹层由两侧的部位共同定义。按显示间隙重新筛选会漏掉其中一侧，把布推出膝窝。
      let parts = 0;
      for (let k = loop.start[v]; k < loop.start[v + 1]; k++) parts |= touching[loop.source[k]];
      if (!parts) continue;
      const o = v * 3;
      // 平滑处一步到位；肘窝的折角两侧坡度不同，一步会差一点
      for (let k = 0; k < CLEAR_STEPS; k++) {
        if (body.distance(x[o], x[o + 1], x[o + 2], parts) >= CLEARANCE) break;
        const depth = CLEARANCE - body.gradient(x[o], x[o + 1], x[o + 2], parts, slope);
        const s = depth / slope.lengthSq();
        x[o] += slope.x * s;
        x[o + 1] += slope.y * s;
        x[o + 2] += slope.z * s;
      }
    }
  }

  /** 解算网格的边跨过板角时，细分点会切进圆角。按 onBoard 相同的圆角盒和布厚求接触点。 */
  private clearBoard(top: number): void {
    const { width, height, depth, round, z } = BOARD;
    const x = this.positions, radius = round + this.thickness;
    const move = (o: number) => {
      x[o] += slope.x;
      x[o + 1] += slope.y;
      x[o + 2] += slope.z;
    };
    // 对边中点和三角形重心的接触，参与的顶点权重相等，沿法线移动同样的距离。
    const point = new Vector3(), other = new Vector3();
    const project = (i: number, j?: number, k?: number) => {
      point.fromArray(x, i);
      if (j !== undefined) point.add(other.fromArray(x, j));
      if (k !== undefined) point.add(other.fromArray(x, k));
      if (j !== undefined) point.divideScalar(k === undefined ? 2 : 3);
      const dx = point.x, dy = point.y - top + height / 2, dz = point.z - z;
      if (Math.abs(dy) >= height / 2 + this.thickness) return;
      const a = Math.abs(dx) - width / 2 + round;
      const b = Math.abs(dy) - height / 2 + round;
      const c = Math.abs(dz) - depth / 2 + round;
      slope.set(Math.max(a, 0), Math.max(b, 0), Math.max(c, 0));
      const d = slope.length();
      if (d >= radius) return;
      if (d > 0) slope.multiplyScalar((radius - d) / d);
      else {
        const nearest = Math.max(a, b, c);
        slope.setComponent(nearest === a ? 0 : nearest === c ? 2 : 1, radius - nearest);
      }
      slope.x *= Math.sign(dx);
      slope.y *= Math.sign(dy);
      slope.z *= Math.sign(dz);
      move(i);
      if (j !== undefined) move(j);
      if (k !== undefined) move(k);
    };
    for (let o = 0; o < x.length; o += 3) project(o);
    const { index } = this.loop;
    const high = top + this.thickness, low = top - height - this.thickness;
    for (let t = 0; t < index.length; t += 3) {
      const i = 3 * index[t], j = 3 * index[t + 1], k = 3 * index[t + 2];
      if (Math.min(x[i + 1], x[j + 1], x[k + 1]) >= high || Math.max(x[i + 1], x[j + 1], x[k + 1]) <= low) continue;
      project(i, j);
      project(j, k);
      project(k, i);
      project(i, j, k);
    }
  }

  /** 由模拟出的布料顶点求曲面的位置与法线。touching：贴近人台 body 的布料顶点 */
  update(cloth: Float32Array, body: BodyShape, touching: Uint32Array): void {
    const { loop, filling, positions, normals } = this;
    refineSurface(loop, cloth, 3, this.spread, positions);
    this.clearBody(body, touching);
    this.folded?.constrain(cloth, positions);
    if (body.pose.board && body.pose.stool > 0) this.clearBoard(body.pose.stool);
    vertexNormals(positions, loop.index, normals, this.normalIndex);
    if (!filling) return;
    this.puff(cloth, filling);
    // 按鼓起后的形状重算法线
    vertexNormals(positions, loop.index, normals, this.normalIndex);
  }

  /** 各点沿法线鼓起。先在布料的顶点上粗量一遍，挤的地方再在曲面上细量：折得比布料网格还密的褶子只有细分后才看得出 */
  private puff(cloth: Float32Array, { loft, height, normals: clothNormals, coarse, fine, curvature }: Filling): void {
    const { loop, positions, normals } = this;
    const crowded = ROOMY / loft;
    coarse.measure(cloth, vertexNormals(cloth, this.clothIndex, clothNormals), () => true);
    fine.measure(positions, normals, (v) => {
      for (let k = loop.start[v]; k < loop.start[v + 1]; k++) if (coarse.curvature[loop.source[k]] > crowded) return height[v] > 0;
      return false;
    });
    // 空隙只在顶点上量，三角形中间可能更挤：各点取所在三角形里最挤的。陡的折角里三角形很窄，没碰到别处的布自己就先翻面，一并算上
    curvature.fill(0);
    for (let t = 0; t < loop.index.length; t += 3) {
      const a = loop.index[t], b = loop.index[t + 1], c = loop.index[t + 2];
      const sharpest = Math.max(fine.curvature[a], fine.curvature[b], fine.curvature[c], pinch(positions, normals, a, b, c));
      curvature[a] = Math.max(curvature[a], sharpest);
      curvature[b] = Math.max(curvature[b], sharpest);
      curvature[c] = Math.max(curvature[c], sharpest);
    }
    for (let v = 0; v < loop.count; v++) {
      // 圆滑的上限：宽敞处几乎就是原来的高度，越挤越接近 ROOM_SHARE × 半径
      const lift = height[v] / (1 + ((height[v] * curvature[v]) / ROOM_SHARE) ** 4) ** 0.25;
      for (let k = v * 3; k < v * 3 + 3; k++) positions[k] += normals[k] * lift;
    }
  }
}

/**
 * 两片布对折后，细分的收缩补偿和人台投影都可能把一层推到另一层外面。
 * 在折回处沿用解算三角形的重心坐标；展开时逐渐恢复光顺曲面。
 * 权重取相邻面法线的正向投影平方，平摊和折回两端的变化率都为零。
 */
class FoldedSurface {
  readonly smooth: Float32Array;

  constructor(readonly coarseCount: number, private readonly loop: Subdivision, private readonly hinges: Uint32Array) {
    this.smooth = new Float32Array(loop.count);
  }

  constrain(x: Float32Array, out: Float32Array): void {
    const { smooth, hinges, coarseCount, loop: { start, source, count } } = this;
    smooth.fill(1, 0, coarseCount);
    for (let i = 0; i < hinges.length; i += 4) {
      const a = hinges[i], b = hinges[i + 1], p = hinges[i + 2], q = hinges[i + 3];
      side(x, a, b, along.p);
      side(x, a, p, along.q);
      side(x, a, q, turn.p);
      const first = along.normal.crossVectors(along.p, along.q);
      const second = product.crossVectors(turn.p, along.p);
      const dot = first.dot(second);
      const w = dot > 0 ? dot * dot / (first.lengthSq() * second.lengthSq()) : 0;
      for (let j = i; j < i + 4; j++) smooth[hinges[j]] = Math.min(smooth[hinges[j]], w);
    }
    // 边点由两侧共用。Loop 权重表前两项为边的端点，线性细分时各占一半。
    for (let v = 0; v < count; v++) {
      const a = v < coarseCount ? v : source[start[v]];
      const b = v < coarseCount ? v : source[start[v] + 1];
      // 两端都允许平滑时才能移动边点，否则边的中点会穿过折回的那一层。
      const w = smooth[v] = Math.min(smooth[a], smooth[b]);
      for (let k = 0; k < 3; k++) {
        const linear = (x[3 * a + k] + x[3 * b + k]) / 2;
        const o = v * 3 + k;
        out[o] = linear + w * (out[o] - linear);
      }
    }
  }
}

/** 裁片的顶点在折痕处按两侧的法线拆开：先用到的一侧保留原来的序号，另一侧接在最后 */
function splitCut({ index, uv }: Pick<Cut, 'index' | 'uv'>, cloth: Uint32Array, normals: Uint32Array): { cut: Cut; normalOf: Uint32Array } {
  const count = uv.length / 2;
  const vertex = Array<number>(count), normalOf = Array<number>(count), from: number[] = [];
  const added = new Map<string, number>();
  const out = index.map((v, corner) => {
    const n = normals[corner];
    if (normalOf[v] === undefined) [vertex[v], normalOf[v]] = [cloth[corner], n];
    if (normalOf[v] === n) return v;
    const key = `${v},${n}`;
    if (!added.has(key)) {
      added.set(key, vertex.length);
      from.push(v);
      vertex.push(cloth[corner]);
      normalOf.push(n);
    }
    return added.get(key)!;
  });
  return {
    cut: { index: out, uv: Float32Array.from([...uv, ...from.flatMap((v) => [uv[v * 2], uv[v * 2 + 1]])]), vertex: Uint32Array.from(vertex) },
    normalOf: Uint32Array.from(normalOf),
  };
}

/**
 * 三角形 abc 的三个顶点沿各自的法线移开同样的高度 h，法线互相收拢时三角形越移越小，到某个高度翻面：返回 1 ÷ 这个高度，不会翻面时为 0。
 * 移开后的面积（在原来的平面上）是 h 的二次式 s0 + s1 h + s2 h²，除以 h² 就是 1/h 的二次方程，取较大的根
 */
function pinch(x: Float32Array, normals: Float32Array, a: number, b: number, c: number): number {
  side(x, a, b, along.p);
  side(x, a, c, along.q);
  side(normals, a, b, turn.p);
  side(normals, a, c, turn.q);
  const plane = along.normal.crossVectors(along.p, along.q);
  const s0 = plane.lengthSq();
  const s1 = plane.dot(product.crossVectors(along.p, turn.q)) + plane.dot(product.crossVectors(turn.p, along.q));
  const s2 = plane.dot(product.crossVectors(turn.p, turn.q));
  return s0 > 0 ? Math.max((-s1 + Math.sqrt(Math.max(s1 * s1 - 4 * s0 * s2, 0))) / (2 * s0), 0) : 0;
}
const along = { p: new Vector3(), q: new Vector3(), normal: new Vector3() };
const turn = { p: new Vector3(), q: new Vector3() };
const product = new Vector3();

/** data 里从第 i 点到第 j 点的差 */
function side(data: Float32Array, i: number, j: number, out: Vector3): void {
  out.set(data[j * 3] - data[i * 3], data[j * 3 + 1] - data[i * 3 + 1], data[j * 3 + 2] - data[i * 3 + 2]);
}

/** 羽绒服的充绒 */
interface Filling {
  /** 鼓起的最大高度（米） */
  loft: number;
  /** 曲面各点在宽敞处鼓起的高度（米） */
  height: Float32Array;
  /** 布料各顶点的外法线 */
  normals: Float32Array<ArrayBuffer>;
  /** 布料顶点与曲面各点外面的空隙 */
  coarse: Headroom;
  fine: Headroom;
  /** 曲面各点限制鼓起高度的曲率（内切球的、三角形翻面的），取所在三角形里最大的 */
  curvature: Float32Array;
}

/**
 * 细分一次，薄布补回 Loop 细分的收缩：它把凸起处往里收（折痕被磨圆，紧贴着手肘的袖子能收掉 3mm，削进手臂里）。
 * 先量出各点细分后被移动了多少，反方向预先移开同样的量再细分，曲面就基本穿过模拟的点
 */
function refineSurface(table: Subdivision, data: Float32Array, dim: number, spread: Float32Array<ArrayBuffer> | null, out?: Float32Array<ArrayBuffer>): Float32Array<ArrayBuffer> {
  if (!spread) return refine(table, data, dim, out);
  refine(table, data, dim, spread);
  for (let i = 0; i < data.length; i++) spread[i] = 2 * data[i] - spread[i];
  return refine(table, spread, dim, out);
}

/**
 * 羽绒服曲面各点在宽敞处鼓起的高度：两条绗线之间鼓成圆弧，绗线处压平到 0；裁片的四周（缝线、下摆、袖口）也是压平的，
 * 按到轮廓的距离斜着收下去（网格的边有 9mm 长，收得太陡就成了锯齿）。第 t 个细分后的三角形属于第 panel[t / 4] 片
 */
function quiltHeight(cut: Cut, count: number, panel: Uint8Array, outlines: CutOutline[], { spacing, puff }: Quilting): Float32Array {
  const out = new Float32Array(count).fill(Infinity);
  const done = new Uint8Array(cut.vertex.length);
  cut.index.forEach((v, corner) => {
    if (done[v]) return;
    done[v] = 1;
    const { quilt, points } = outlines[panel[Math.floor(corner / 12)]];
    const x = cut.uv[v * 2], y = cut.uv[v * 2 + 1];
    const rise = Math.min(quilt === null ? 0 : outlineDistance(points, x, y) / SEAM_TAPER, 1);
    const height = quilt === null ? 0 : puff * Math.sqrt(Math.abs(Math.sin((Math.PI * (y - quilt)) / spacing))) * rise * (2 - rise);
    // 缝线上的点在两片裁片上各有一个，取低的
    out[cut.vertex[v]] = Math.min(out[cut.vertex[v]], height);
  });
  return out;
}

/** 点到闭合折线的距离 */
function outlineDistance(points: Float32Array, x: number, y: number): number {
  let d2 = Infinity;
  for (let i = 0, j = points.length - 2; i < points.length; j = i, i += 2) {
    const ux = points[i] - points[j], uy = points[i + 1] - points[j + 1];
    const wx = x - points[j], wy = y - points[j + 1];
    const t = Math.min(Math.max((wx * ux + wy * uy) / (ux * ux + uy * uy || 1), 0), 1);
    d2 = Math.min(d2, (wx - t * ux) ** 2 + (wy - t * uy) ** 2);
  }
  return Math.sqrt(d2);
}
