import { BufferAttribute, BufferGeometry, Color, Mesh, type Object3D } from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { clipMesh } from '../math/clip';
import { surfaceNets } from '../math/surfaceNets';
import type { FabricFinish } from '../render/materials';
import { BodyShape, bodyParts, jointShape, partsOf } from './bodyShape';
import { meets } from './partSet';
import type { Figure, FormName } from './figures';
import { TORSO_JOINT_COUNT, baseName, restFrames, type TorsoFrames } from './skeleton';
import { INFLUENCES, LinearBlendSkin } from './skinning';

/** 人台的颜色与质感：浅灰的亚麻布 */
export const DRESS_FORM_COLOR = '#b9b4ab';
export const DRESS_FORM_FINISH: FabricFinish = { roughness: 0.9, sheen: 0.35, sheenRoughness: 0.7, specularIntensity: 0.2, clearcoat: 0, clearcoatRoughness: 0 };
/** 人台网格的采样间距（米）：人台大多被衣服盖住，露出的颈、腕、腰臀不需要更细 */
const CELL = 0.012;

/**
 * 人台的网格（人体空间，静止姿态），按蒙皮跟随骨骼。上半身由基本形得到（buildDressForm）；下半身、全身的形体取自真实人体（bench/legs.ts、bench/body.ts）：
 * 腿、脚和敞开的衣襟里面常露在外面，要经得起看；布料碰撞用的是拟合它的基本形，深屈膝时还要同步处理脚跟对臀部的挤压。
 */
export type SkinnedForm = BufferGeometry;

export function buildSkinnedForm(scene: Object3D, name: FormName): SkinnedForm {
  const { geometry } = scene.getObjectByName(name) as Mesh;
  return tint(geometry);
}

export function bindForm(form: SkinnedForm, figure: Figure): LinearBlendSkin {
  const { skinWeight, skinIndex } = form.attributes;
  // 文件里的权重为归一化字节，直接读底层数组时需还原为 0～1。
  const weights = Float32Array.from(skinWeight.array, (w) => w / 255);
  return new LinearBlendSkin(restFrames(figure), skinIndex.array, weights);
}

/** 绑定网格保持不变，只在姿态变化时重新蒙皮，避免在上一帧被压缩的表面上累积形变。 */
export class PosedForm {
  readonly geometry: BufferGeometry;
  private readonly skin: LinearBlendSkin;
  private readonly rest: Float32Array;
  private readonly posed: Float32Array;
  private readonly snug: Float32Array;
  /** 关节两侧的蒙皮权重差决定受压方向，乘积决定两侧共同牵动的程度。 */
  private readonly folds: { side: Float32Array; shared: Float32Array }[];
  private readonly mobility: Float32Array;
  /** 要贴到布底下的顶点 */
  private readonly covered: number[];

  constructor(form: SkinnedForm, private readonly figure: Figure) {
    this.skin = bindForm(form, figure);
    this.rest = Float32Array.from(form.attributes.position.array);
    this.posed = new Float32Array(this.rest.length);
    const masks = Array.from({ length: TORSO_JOINT_COUNT }, (_, joint) => partsOf(figure, (p) => p.joint === joint));
    this.folds = bodyParts(figure).joints.map(({ proximal, distal }) => {
      const a = skinValues(form, (j) => Number(meets(masks[j], proximal)));
      const b = skinValues(form, (j) => Number(meets(masks[j], distal)));
      return { side: b.map((w, v) => w - a[v]), shared: b.map((w, v) => 2 * w * a[v]) };
    });
    this.mobility = new Float32Array(form.attributes.position.count);
    this.snug = skinValues(form, (joint) => Number(BARE.includes(baseName(joint))), (bare) => 1 - Math.min(bare, 1));
    this.covered = Array.from(this.snug.keys()).filter((v) => this.snug[v] > 0);
    this.geometry = new BufferGeometry().setIndex(form.index)
      .setAttribute('color', form.attributes.color)
      .setAttribute('position', new BufferAttribute(this.posed, 3));
  }

  update(body: BodyShape, frames: TorsoFrames): void {
    body.setPose(frames);
    if (body.stationary) return;
    const { skin, rest, posed, geometry } = this;
    skin.setPose(frames);
    for (let i = 0; i < rest.length; i += 3) skin.apply(i / 3, rest[i], rest[i + 1], rest[i + 2], false, posed, i);
    const mobility = this.skinMobility(body);
    body.pressSkin(posed, this.folds, mobility);
    body.makeRoomUnderShins(rest, posed);
    geometry.attributes.position.needsUpdate = true;
    geometry.computeVertexNormals();
    let loose: ArrayLike<number> = this.covered;
    for (let k = 0; k < FIT_STEPS; k++) loose = body.fitSkin(posed, geometry.attributes.normal.array as Float32Array, this.snug, !this.figure.mesh, loose, mobility);
    geometry.boundingSphere = null;
  }

  /** 共用关节的皮肤不能同时跟随两侧做完整的位移。沿骨轴的混合方向为 -a·upper + b·fore，
   * 接触力传入、位移传出各投影一次，系数为其长度平方。两段伸直时为 1，对折时为 (a-b)²。 */
  private skinMobility(body: BodyShape): Float32Array | undefined {
    const { wrapped } = body.room;
    if (!wrapped) return;
    const { mobility } = this;
    mobility.fill(1);
    body.folds.forEach(({ distal, upper, fore }, i) => {
      if (!meets(distal, wrapped)) return;
      const { shared } = this.folds[i];
      const bend = 1 + upper.dot(fore);
      for (let v = 0; v < mobility.length; v++) mobility[v] *= 1 - bend * shared[v];
    });
    return mobility;
  }
}

/** 贴到布底下分几步走：关节处平滑合并的距离不是真实的距离，一步走不到 */
const FIT_STEPS = 2;

/** 小腿、脚和手常露在外面，保持真实人体的形状；其余部位贴到布底下，按蒙皮权重过渡 */
const BARE: readonly string[] = ['knee', 'ankle', 'toe', 'wrist'];

/** 将每根骨骼的标量按蒙皮权重插值到皮肤上。 */
function skinValues({ attributes: { skinIndex, skinWeight } }: SkinnedForm, value: (joint: number) => number, map = (x: number) => x): Float32Array {
  const values = Array.from({ length: TORSO_JOINT_COUNT }, (_, joint) => value(joint));
  return Float32Array.from({ length: skinIndex.count }, (_, v) => {
    let sum = 0;
    for (let i = v * INFLUENCES; i < (v + 1) * INFLUENCES; i++) sum += values[skinIndex.array[i]] * skinWeight.array[i];
    return map(sum / 255);
  });
}

function tint(geometry: BufferGeometry): BufferGeometry {
  const { r, g, b } = new Color(DRESS_FORM_COLOR);
  const colors = new Float32Array(geometry.getAttribute('position').count * 3);
  for (let i = 0; i < colors.length; i += 3) colors.set([r, g, b], i);
  return geometry.setAttribute('color', new BufferAttribute(colors, 3));
}

/**
 * 上半身人台的网格：每根骨骼上的基本形（bodyShape.ts）各自网格化成一块，整块跟随那根骨骼，并成一张。
 * 各块的并集总在布料碰撞的形体（各骨骼之间也平滑合并）里面或表面上；颈根、肩、肘、腰这些接缝处差出的一厘米，
 * 由 PosedForm 贴合时补上：两块都移到平滑合并后的同一个表面上，看不出接缝
 */
export function buildDressForm(figure: Figure): SkinnedForm {
  const parts: BufferGeometry[] = [];
  for (let joint = 0; joint < TORSO_JOINT_COUNT; joint++) {
    const shape = jointShape(figure, joint);
    if (!shape) continue;
    const whole = surfaceNets((x, y, z) => shape.distance(x, y, z), shape.bounds, CELL);
    const { positions, normals, index } = shape.cut ? clipMesh(whole, shape.cut) : whole;
    const count = positions.length / 3;
    const joints = new Uint8Array(count * INFLUENCES), weights = new Uint8Array(count * INFLUENCES);
    for (let k = 0; k < joints.length; k += INFLUENCES) {
      joints[k] = joint;
      weights[k] = 255;
    }
    parts.push(new BufferGeometry().setIndex(new BufferAttribute(index, 1))
      .setAttribute('position', new BufferAttribute(positions, 3))
      .setAttribute('normal', new BufferAttribute(normals, 3))
      .setAttribute('skinIndex', new BufferAttribute(joints, INFLUENCES))
      .setAttribute('skinWeight', new BufferAttribute(weights, INFLUENCES, true)));
  }
  return tint(mergeGeometries(parts));
}
