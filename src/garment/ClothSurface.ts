import { Vector3 } from 'three';
import { normalGroups, normalRegions } from '../math/normalGroups';
import { vertexNormals } from '../math/normals';
import { refine, subdivision, type Subdivision } from '../math/subdivide';
import type { BodyShape } from '../torso/bodyShape';
import { union } from '../torso/partSet';
import { refineSkin, type SkinWeights } from '../torso/skinning';
import { BOARD } from '../torso/stool';
import type { Cut, CutOutline, Quilting } from './cut';
import { Headroom } from './Headroom';
import type { GarmentMesh } from './pattern';

/** 曲面离人台至少这么远（米）：恰好在表面上时两者交替遮挡 */
const CLEARANCE = 5e-4;
/** 人台上最弯的地方大致的曲率半径（米）：两个顶点之间的直边在这里陷得最深 */
const TIGHTEST = 0.0285;
/** 落在人台里的点最多推几步 */
const CLEAR_STEPS = 4;
/** 坐板上的布最多推几遍；离板面差这么一点（米）就算推到了 */
const BOARD_STEPS = 10;
const BOARD_SLACK = 1e-5;
/** 鼓起的布在缝线旁收平的宽度（米） */
const SEAM_TAPER = 0.035;
/** 鼓起的高度不超过内切球半径的这一比例：半径只量到网格的顶点，顶点之间的布可能更近 */
const ROOM_SHARE = 0.6;
/** 布料顶点处鼓起的最大高度超过内切球半径的这一比例，周围的曲面才细量：低于它时鼓起的高度几乎不受影响 */
const ROOMY = 0.3;
/** 画出来的面边长不超过这么大（米），网格粗、细分一次还超过时再细分一次：轮廓上看不出折线 */
const SMOOTH_FACE = 0.016;
const slope = new Vector3();

/** 在加密的网格上算出的布形：各布点的位置、贴近人台的哪些部位，source 见 corresponding */
export interface DenseCloth {
  positions: Float32Array;
  touched: Float64Array;
  source: Uint32Array;
}

/**
 * 显示用的衣服曲面：模拟的网格 Loop 细分一次，褶子的轮廓圆顺、没有网格的折线；
 * 羽绒服各点再沿法线鼓起（绗线之间的充绒），折进去、外面有别的布挡着的地方少鼓一些（见 Headroom）。裁片图上的 UV 同步细分，两者的三角形一一对应。
 * 网格粗时（见 SMOOTH_FACE）和停稳后要加密的衣服，把避开人台、鼓好充绒的曲面再细分一次，只为画得圆顺：这些逐点的计算仍只在粗的一层上做
 */
export class ClothSurface {
  /** 细分后的裁片：顶点对应到细分后的布料顶点；原来的裁片顶点序号不变，折痕上的点两侧各有一个 */
  readonly cut: Cut;
  /** 裁片各顶点用哪一条法线；除了折痕上的点，就是它对应的布料顶点的那一条 */
  readonly normalOf: Uint32Array;
  /** 布料网格细分一次：避让人台、坐板和充绒都在这一层上做 */
  private readonly loop: Subdivision;
  /** 细分一次的顶点；不必再分时就是 positions */
  private readonly base: Float32Array<ArrayBuffer>;
  /** 再细分一次；不必再分时为 null */
  private readonly finer: { loop: Subdivision; spread: Float32Array<ArrayBuffer> } | null;
  private readonly folded: FoldedSurface | null;
  /** 充绒；不鼓起的衣服为 null */
  private readonly filling: Filling | null;
  private readonly normalIndex: Uint32Array;
  /** 细分后的布料三角形 */
  readonly index: Uint32Array;
  /** 细分后的布料顶点，缝线两侧共用（法线在缝线处连续，在折痕处断开） */
  readonly positions: Float32Array<ArrayBuffer>;
  readonly normals: Float32Array<ArrayBuffer>;
  /** 各点的蒙皮（版型姿态绑定） */
  readonly skin: SkinWeights;
  private readonly clothIndex: Uint32Array;
  /** 单层布细分前用来补偿收缩的临时数组。 */
  private readonly spread: Float32Array<ArrayBuffer> | null;
  /** 细分顶点离人台的最小距离：顶点都在外面时，边的中间仍会陷进弧面，深度与边长的平方成正比 */
  private readonly clearance: number;

  constructor({ index, positions, cell, cut, panel, folds, sheet, joints, weights, fasteners, registration, lined, refined }: GarmentMesh, private readonly thickness: number) {
    const count = positions.length / 3;
    const pressed = new Set(folds.filter(({ angle }) => angle !== 0).map(({ a, b }) => edgeKey(count, a, b)));
    // 保留两层布的实际扣合位置，避免平滑时把已压紧的扣点再次分开。
    const anchors = new Set(fasteners.flatMap(({ center, button }) => [center, button]));
    for (const v of registration ?? []) anchors.add(v);
    const first = smoothSheet({ index, count, cut, pressed }, anchors);
    this.loop = first.loop;
    const face = typicalEdge(cut) / 2;
    this.clearance = Math.max(CLEARANCE, face ** 2 / (8 * TIGHTEST));
    // 充绒的基面和有里片的面布都不能越过相邻层。直接用 Loop 凸组合，避免反向补偿把折角推出去。
    // 基面与裁片坐标使用同样的细分规则，绗线跟随布面。
    this.spread = sheet.quilting || lined ? null : new Float32Array(positions.length);
    this.folded = pressed.size ? new FoldedSurface(count, first.loop, index, !!this.spread) : null;
    const uv = refineSurface(first.flat, cut.uv, 2, this.spread && new Float32Array(cut.uv.length));
    const second = refined || face > SMOOTH_FACE ? smoothSheet(first.sheet, anchors) : null;
    this.finer = second && { loop: second.loop, spread: new Float32Array(first.loop.count * 3) };
    const { sheet: shown } = second ?? first;
    const groups = normalGroups(shown.index, shown.count, (a, b) => shown.pressed.has(edgeKey(shown.count, a, b)));
    this.index = shown.index;
    this.normalIndex = groups.index;
    const split = splitCut({ index: shown.cut.index, uv: second ? refineSurface(second.flat, uv, 2, new Float32Array(uv.length)) : uv }, shown.index, groups.index);
    this.cut = split.cut;
    this.normalOf = split.normalOf;
    this.filling = sheet.quilting && {
      loft: sheet.quilting.puff,
      curvature: new Float32Array(this.loop.count),
      height: quiltHeight({ ...first.sheet.cut, uv }, this.loop.count, panel, sheet.outlines, sheet.quilting),
      normals: new Float32Array(positions.length),
      baseNormals: new Float32Array(this.loop.count * 3),
      coarse: new Headroom(positions.length / 3, sheet.quilting.puff, cell),
      fine: new Headroom(this.loop.count, sheet.quilting.puff, cell / 2),
    };
    const skin = refineSkin(first.loop, { joints, weights });
    this.skin = second ? refineSkin(second.loop, skin) : skin;
    this.clothIndex = index;
    this.positions = new Float32Array(shown.count * 3);
    this.base = second ? new Float32Array(first.loop.count * 3) : this.positions;
    this.normals = new Float32Array(groups.count * 3);
  }

  /** 加密的求解网格（refineGarment.ts，三角形的次序与细分一次的相同）里，细分一次的各顶点对应哪个布点 */
  corresponding(refined: Uint32Array): Uint32Array {
    const source = new Uint32Array(this.loop.count);
    this.loop.index.forEach((v, corner) => { source[v] = refined[corner]; });
    return source;
  }

  /** 一个细分顶点随哪些布料顶点移动，以及各自的权重。 */
  influences(v: number, add: (vertex: number, weight: number) => void): void {
    if (!this.finer) return this.baseInfluences(v, add);
    const { start, source, weight } = this.finer.loop;
    for (let k = start[v]; k < start[v + 1]; k++) this.baseInfluences(source[k], (vertex, share) => add(vertex, share * weight[k]));
  }

  private baseInfluences(v: number, add: (vertex: number, weight: number) => void): void {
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

  /**
   * 线稿的折面编号。沿法线连续的三角形分组，普通裁片缝两侧仍属于同一面。
   * 只在穿衣时算一次，布料变形、两层贴合都不会改变折面的归属。
   */
  foldIds(firstId: number): Float32Array {
    const count = this.normals.length / 3;
    if (count === this.positions.length / 3) return new Float32Array();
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
  private clearBody(body: BodyShape, touching: Float64Array, dense: DenseCloth | null): void {
    const { loop, base: x, clearance } = this;
    for (let v = 0; v < loop.count; v++) {
      // 夹层由两侧的部位共同定义。按显示间隙重新筛选会漏掉其中一侧，把布推出膝窝。
      let parts = dense ? dense.touched[dense.source[v]] : 0;
      for (let k = loop.start[v]; !dense && k < loop.start[v + 1]; k++) parts = union(parts, touching[loop.source[k]]);
      if (!parts) continue;
      const o = v * 3;
      // 平滑处一步到位；肘窝的折角两侧坡度不同，一步会差一点
      for (let k = 0; k < CLEAR_STEPS; k++) {
        if (body.distance(x[o], x[o + 1], x[o + 2], parts) >= clearance) break;
        const depth = clearance - body.gradient(x[o], x[o + 1], x[o + 2], parts, slope);
        const s = depth / slope.lengthSq();
        x[o] += slope.x * s;
        x[o + 1] += slope.y * s;
        x[o + 2] += slope.z * s;
      }
    }
  }

  /**
   * 解算网格的边跨过板角时，细分点会切进圆角。按 onBoard 相同的圆角盒和布厚求接触点。
   * 板角上一个点受顶面、侧面几处接触先后推动，后一次可能把它推回板里，要反复推到都在板外。
   */
  private clearBoard(top: number): void {
    const { width, height, depth, round, z } = BOARD;
    const x = this.base, radius = round + this.thickness;
    const move = (o: number) => {
      x[o] += slope.x;
      x[o + 1] += slope.y;
      x[o + 2] += slope.z;
    };
    let settled = false;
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
      if (d >= radius - BOARD_SLACK) return;
      settled = false;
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
    // 裙子大部分离坐板很远，先挑出碰得到坐板的三角形，只反复推这些
    const { index } = this.loop, reach = this.thickness;
    const middle = [0, top - height / 2, z], half = [width / 2 + reach, height / 2 + reach, depth / 2 + reach];
    const near: number[] = [];
    for (let t = 0; t < index.length; t += 3) {
      const i = 3 * index[t], j = 3 * index[t + 1], k = 3 * index[t + 2];
      const apart = half.some((h, a) => Math.min(x[i + a], x[j + a], x[k + a]) >= middle[a] + h || Math.max(x[i + a], x[j + a], x[k + a]) <= middle[a] - h);
      if (!apart) near.push(i, j, k);
    }
    for (let step = 0; step < BOARD_STEPS && !settled; step++) {
      settled = true;
      for (const o of near) project(o);
      for (let t = 0; t < near.length; t += 3) {
        const i = near[t], j = near[t + 1], k = near[t + 2];
        project(i, j);
        project(j, k);
        project(k, i);
        project(i, j, k);
      }
    }
  }

  /**
   * 由模拟出的布料顶点求曲面的位置与法线。touching：贴近人台 body 的布料顶点；
   * dense：停稳后在加密的网格上算过的，细分一次的那一层直接取它的布点
   */
  update(cloth: Float32Array, body: BodyShape, touching: Float64Array, dense: DenseCloth | null = null): void {
    const { loop, base, finer, filling, positions, index, normals } = this;
    if (dense) dense.source.forEach((from, v) => { for (let d = 0; d < 3; d++) base[3 * v + d] = dense.positions[3 * from + d]; });
    else refineSurface(loop, cloth, 3, this.spread, base);
    // 有里片的面布在细分时直接截断内缩，不再沿人台法线外推，避免跨过相邻布层。
    // 单层布的粗网格需先拉直折痕再推离人台；细网格先推再拉直，以免里层翻出。
    const gap = Math.max(0, body.room.crevice - this.thickness - this.clearance);
    const folded = dense ? null : this.folded;
    if (finer) folded?.constrain(cloth, base, gap, body, this.thickness);
    if (!folded || folded.extrapolate) this.clearBody(body, touching, dense);
    if (!finer) folded?.constrain(cloth, base, gap, body, this.thickness);
    if (body.pose.board && body.pose.stool > 0) this.clearBoard(body.pose.stool);
    if (filling) this.puff(cloth, filling);
    if (finer) refineSurface(finer.loop, base, 3, finer.spread, positions);
    vertexNormals(positions, index, normals, this.normalIndex);
  }

  /** 各点沿法线鼓起。先在布料的顶点上粗量一遍，挤的地方再在曲面上细量：折得比布料网格还密的褶子只有细分后才看得出 */
  private puff(cloth: Float32Array, { loft, height, normals: clothNormals, baseNormals: normals, coarse, fine, curvature }: Filling): void {
    const { loop, base: positions } = this;
    vertexNormals(positions, loop.index, normals);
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
 * 有收缩补偿时会向外推，折到直角就必须完全停止外推。只取凸组合时，两面法线还没相背就不会折返，
 * 保留完整的曲面插值。相背后按法线的切向分量平方衰减，完全折回时降为零。
 */
class FoldedSurface {
  readonly smooth: Float32Array;
  private readonly hinges: Uint32Array;
  private readonly room: Float32Array | null;

  constructor(readonly coarseCount: number, private readonly loop: Subdivision, private readonly index: Uint32Array, readonly extrapolate: boolean) {
    this.hinges = hingesOf(index, coarseCount);
    this.room = extrapolate ? null : new Float32Array(loop.count);
    this.smooth = new Float32Array(loop.count);
  }

  /**
   * 接触会把三角形压扁，层间隙可能比三角形本身还宽。线性细分的四个子面相似，
   * 内切圆半径都是原来的一半。各顶点移动不超过这个半径，子面在原平面上的投影就不会翻转
   * （直径小于最小高）。共用的顶点和边中点取相邻各面的最小余量。
   */
  private measureRoom(x: Float32Array, gap: number, room: Float32Array): void {
    const { index, loop } = this;
    room.fill(gap);
    for (let i = 0; i < index.length; i += 3) {
      side(x, index[i], index[i + 1], along.p);
      side(x, index[i], index[i + 2], along.q);
      const perimeter = along.p.length() + along.q.length() + along.p.distanceTo(along.q);
      const radius = perimeter > 0 ? along.normal.crossVectors(along.p, along.q).length() / (2 * perimeter) : 0;
      if (radius >= gap) continue;
      for (let k = 0; k < 3; k++) {
        // 角上的子面按原顶点、出边中点、入边中点排列。
        const corner = 4 * i + 3 * k;
        const v = loop.index[corner], mid = loop.index[corner + 1];
        room[v] = Math.min(room[v], radius);
        room[mid] = Math.min(room[mid], radius);
      }
    }
  }

  constrain(x: Float32Array, out: Float32Array, gap: number, body: BodyShape, thickness: number): void {
    const { smooth, hinges, room, coarseCount, loop: { start, source, count } } = this;
    if (room) this.measureRoom(x, gap, room);
    smooth.fill(1, 0, coarseCount);
    for (let i = 0; i < hinges.length; i += 4) {
      const a = hinges[i], b = hinges[i + 1], p = hinges[i + 2], q = hinges[i + 3];
      side(x, a, b, along.p);
      side(x, a, p, along.q);
      side(x, a, q, turn.p);
      const first = along.normal.crossVectors(along.p, along.q);
      const second = product.crossVectors(turn.p, along.p);
      const dot = first.dot(second);
      const cos2 = dot * dot / (first.lengthSq() * second.lengthSq());
      const w = this.extrapolate ? (dot > 0 ? cos2 ** 2 : 0) : (dot >= 0 ? 1 : Math.max(0, 1 - cos2));
      for (let j = i; j < i + 4; j++) smooth[hinges[j]] = Math.min(smooth[hinges[j]], w);
    }
    // 边点由两侧共用。Loop 权重表前两项为边的端点，线性细分时各占一半。
    for (let v = 0; v < count; v++) {
      const a = v < coarseCount ? v : source[start[v]];
      const b = v < coarseCount ? v : source[start[v] + 1];
      // 两端都允许平滑时才能移动边点，否则边的中点会穿过折回的那一层。
      let w = Math.min(smooth[a], smooth[b]);
      // 内外层共用间隙。细分和贴体投影合起来，最多把面布从求解三角形移到层间中面。
      if (room && w > 0) {
        const px = (x[3 * a] + x[3 * b]) / 2;
        const py = (x[3 * a + 1] + x[3 * b + 1]) / 2;
        const pz = (x[3 * a + 2] + x[3 * b + 2]) / 2;
        const dx = out[3 * v] - px, dy = out[3 * v + 1] - py, dz = out[3 * v + 2] - pz;
        const shift = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (w * shift > room[v]) w = room[v] / shift;
        // 里片可能先接触人台，面布没有对应的接触记录。按实际位移限制内缩，避免向外推穿邻层。
        w *= body.limitInset(px, py, pz, w * dx, w * dy, w * dz, thickness, gap);
      }
      smooth[v] = w;
      for (let k = 0; k < 3; k++) {
        const linear = (x[3 * a + k] + x[3 * b + k]) / 2;
        const o = v * 3 + k;
        out[o] = linear + w * (out[o] - linear);
      }
    }
  }
}

/** 裁片上三角形的平均边长（米），按面积加权。疏密不匀的衣服（百褶裙）看的是占大片布面的那些 */
function typicalEdge({ index, uv }: Pick<Cut, 'index' | 'uv'>): number {
  let area = 0, sum = 0;
  for (let t = 0; t < index.length; t += 3) {
    const [a, b, c] = [index[t] * 2, index[t + 1] * 2, index[t + 2] * 2];
    const [ux, uy, vx, vy] = [uv[b] - uv[a], uv[b + 1] - uv[a + 1], uv[c] - uv[a], uv[c + 1] - uv[a + 1]];
    const share = Math.abs(ux * vy - uy * vx);
    area += share;
    sum += share * (Math.hypot(ux, uy) + Math.hypot(vx, vy) + Math.hypot(ux - vx, uy - vy)) / 3;
  }
  return sum / area;
}

/** 一条边的编号，与方向无关；count 为网格的顶点数 */
const edgeKey = (count: number, a: number, b: number) => Math.min(a, b) * count + Math.max(a, b);
const nextCorner = (i: number) => (i % 3 === 2 ? i - 2 : i + 1);

/** 布料网格与它的裁片图，两者的三角形一一对应；pressed 为熨出的折痕（edgeKey） */
interface Sheet {
  index: Uint32Array;
  count: number;
  cut: Pick<Cut, 'index' | 'vertex'>;
  pressed: ReadonlySet<number>;
}

/**
 * 布料网格与裁片图同步细分一次，sheet 为细分后的。
 * 缝线（两侧三角形在裁片上不共用顶点）与折痕作硬边，线的走向不被两侧的网格带弯。anchors 为不动的布料顶点
 */
function smoothSheet({ index, count, cut, pressed }: Sheet, anchors: ReadonlySet<number>): { loop: Subdivision; flat: Subdivision; sheet: Sheet } {
  const hard = (i: number, j: number) => cut.index[i] !== cut.index[j] || pressed.has(edgeKey(count, index[i], index[nextCorner(i)]));
  const loop = subdivision(index, count, { hard, fixed: (v) => anchors.has(v) });
  const { start } = loop;
  // UV 用同样的规则细分：曲面上的点移到哪里，UV 就跟到哪里，画在裁片上的线不会抖
  const flat = subdivision(cut.index, cut.vertex.length, { fixed: (v) => start[cut.vertex[v] + 1] - start[cut.vertex[v]] === 1 });
  const vertex = new Uint32Array(flat.count);
  flat.index.forEach((v, corner) => { vertex[v] = loop.index[corner]; });
  // 折痕以中点分成两段：第 t 个三角形的第 k 条边，中点是细分后第 4t + k 个三角形的第二个顶点
  const halves = new Set<number>();
  if (pressed.size) index.forEach((a, i) => {
    const b = index[nextCorner(i)];
    if (!pressed.has(edgeKey(count, a, b))) return;
    const middle = loop.index[12 * Math.floor(i / 3) + 3 * (i % 3) + 1];
    halves.add(edgeKey(loop.count, a, middle)).add(edgeKey(loop.count, middle, b));
  });
  return { loop, flat, sheet: { index: loop.index, count: loop.count, cut: { index: flat.index, vertex }, pressed: halves } };
}

/** 每条内部边的两个端点与两侧三角形的对顶点，每边 4 个 */
function hingesOf(index: Uint32Array, count: number): Uint32Array {
  const sides = new Map<number, number>();
  const hinges: number[] = [];
  index.forEach((a, i) => {
    const key = edgeKey(count, a, index[nextCorner(i)]), other = sides.get(key);
    if (other === undefined) sides.set(key, i);
    else hinges.push(index[other], index[nextCorner(other)], index[nextCorner(nextCorner(other))], index[nextCorner(nextCorner(i))]);
  });
  return Uint32Array.from(hinges);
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
  /** 布料各顶点、细分一次的曲面各点鼓起之前的外法线 */
  normals: Float32Array<ArrayBuffer>;
  baseNormals: Float32Array<ArrayBuffer>;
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
