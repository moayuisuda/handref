import {
  Bone,
  BufferAttribute,
  BufferGeometry,
  Color,
  CylinderGeometry,
  ExtrudeGeometry,
  Group,
  InstancedMesh,
  LatheGeometry,
  Matrix4,
  Mesh,
  Path,
  Quaternion,
  Shape,
  Skeleton,
  SkinnedMesh,
  Uint16BufferAttribute,
  Vector2,
  Vector3,
  type Material,
  type Raycaster,
} from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { DRESS_FORM_COLOR, PosedForm, buildDressForm, type SkinnedForm } from '../torso/dressForm';
import { BodyShape } from '../torso/bodyShape';
import type { Figure, FormName } from '../torso/figures';
import { TORSO_JOINT_COUNT, copyFrames, createFrames, interpolateFrames, type TorsoFrames } from '../torso/skeleton';
import { BOARD, FLOOR, STOOL, visibleStoolHeight } from '../torso/stool';
import { BUTTON_ID, FABRIC_ID, readPose, type DressedFrame, type DressedGarment, type GarmentPart } from './clothProtocol';
import { BUTTON_RADIUS, BUTTON_THICKNESS, SHANK_RADIUS } from './placket';
import { patternFrames } from './pattern';
import { PART_ATTRIBUTE } from '../render/LineArtPass';
import { SeamTexture } from './SeamTexture';
import type { SkinnedTrim } from './trims';
import { INFLUENCES, LinearBlendSkin, type SkinWeights } from '../torso/skinning';

/**
 * 人台在场景中的缩放：场景按手的尺寸设计（镜头距离范围、阴影范围、光源距离都以约 0.3m 的主体为准），
 * 半身人台（连同举起的手臂约 0.9m）按这一比例放进去，这些设置不必按主体另调
 */
export const TORSO_SCALE = 0.4;

/** 衣服（连同翻领、纽扣）、皮带、人台的材质 */
export interface GarmentMaterials {
  cloth: Material;
  belt: Material;
  form: Material;
}

/** 人体空间中的点 → 场景中的位置，写入 out：人台的中心（Figure.center）落在场景原点，取景、旋转都围绕它 */
export const scenePoint = ({ center }: Figure, p: Vector3, out: Vector3): Vector3 => out.copy(p).sub(center).multiplyScalar(TORSO_SCALE);
/** 场景中的位置 → 人体空间中的点，写入 out */
export const bodyPoint = ({ center }: Figure, p: Vector3, out: Vector3): Vector3 => out.copy(p).divideScalar(TORSO_SCALE).add(center);

/**
 * 穿着衣服的人台。场景层级：
 *   root（人体空间 → 场景：缩放 TORSO_SCALE，人台的中心落在原点，见 scenePoint）
 *     ├ 各骨骼（人体空间中的位姿）
 *     ├ 人台：按蒙皮跟随骨骼，贴到布底下（dressForm.ts）
 *     ├ clothes
 *     │  ├ 衣服网格（连同皮带）：顶点由 Worker 算好（人体空间），再按蒙皮从那时的姿态带到当前姿态
 *     │  ├ 翻领：按蒙皮跟随骨骼（与衣服的领座同样的蒙皮）
 *     │  └ 纽扣：每帧放到所钉的布料顶点上
 *     └ 有脚的人台脚下的圆台与坐着的凳子（torso/stool.ts）
 * 布料算得比画面慢，动作快时落后不少。上半身人台不等它，骨骼每帧摆成当前姿态（update），衣服绑定在最近一帧结果的姿态上（show），
 * 跟着骨骼走——没有落后时蒙皮是恒等变换，显示的就是模拟的结果；落后时褶子暂时是旧的，布料算到后补准。
 * 布料每秒只算得出十几帧，直接换上去褶子会一跳一跳：新的一帧到了之后，从正显示的形状过渡过去
 */
export class DressedForm {
  readonly root = new Group();
  readonly cloth: SkinnedMesh;
  /** 穿在人台上的一切：衣服、翻领、纽扣 */
  readonly clothes = new Group();
  /** 当前这件衣服的缝线与明线（布料材质的贴图） */
  readonly seams = new SeamTexture();

  /** 已经有一帧衣服可以显示（换另一件、还没生成好时不显示） */
  private wearing = false;
  private shown = true;
  private readonly bones = Array.from({ length: TORSO_JOINT_COUNT }, () => new Bone());
  /** 同一组骨骼的两种绑定姿态：翻领在版型姿态，衣服在最近一帧模拟结果的姿态 */
  private readonly skeleton: Skeleton;
  private readonly clothSkeleton: Skeleton;
  /** 人台：按蒙皮跟随骨骼的网格 */
  private form!: { mesh: Mesh; posed: PosedForm };
  /** 布料碰撞用的形体，人台贴合着它；穿上衣服才有，肘窝、膝窝里让出的缝由布料决定 */
  private body: BodyShape | null = null;
  private readonly floor = support(FLOOR);
  private readonly stool = new Stool();
  private collar: SkinnedMesh | null = null;
  private buttons: InstancedMesh | null = null;
  private shanks: InstancedMesh | null = null;
  private anchors: Uint32Array = new Uint32Array();
  private buttonVertices: Uint32Array = new Uint32Array();
  private materials: GarmentMaterials | null = null;
  /** 最近一帧模拟结果对应的姿态 */
  private bound: TorsoFrames;
  /** 有腿的人台：裙身只绑定骨盆，腿不能抢在布面之前穿过去，所以按布料的同一进度插值人台与凳面。上半身人台为 null，直接摆成当前姿态 */
  private trailing: { start: TorsoFrames; shown: TorsoFrames } | null = null;
  /** 正在过渡到的形状，与过渡开始时还差多少（位置、法线，在 bound 姿态下） */
  private readonly morphs = [new Morph('position'), new Morph('normal')] as const;
  /** 这次过渡已经走了多久、一共多久（秒） */
  private elapsed = 0;
  private duration = 0;

  constructor(
    figure: Figure,
    private readonly forms: (name: FormName) => SkinnedForm,
  ) {
    this.skeleton = new Skeleton(this.bones);
    this.clothSkeleton = new Skeleton(this.bones);
    this.bound = this.stand(figure);
    this.cloth = skinned(surfaceGeometry(new Uint32Array(), [], new Float32Array(), { joints: new Uint16Array(), weights: new Float32Array() }, new Float32Array()), this.clothSkeleton);
    this.cloth.name = 'cloth';
    this.undress();
    this.floor.position.z = FLOOR.z;
    this.clothes.add(this.cloth);
    this.root.add(this.clothes, this.floor, this.stool, ...this.bones);
    this.root.scale.setScalar(TORSO_SCALE);
    this.root.name = 'dressed-form';
  }

  /** 切换人台，衣服随之脱下。返回还没有衣服结果时的绑定姿态 */
  stand(figure: Figure): TorsoFrames {
    this.undress();
    this.form?.mesh.removeFromParent();
    this.form?.mesh.geometry.dispose();
    const posed = new PosedForm(figure.mesh ? this.forms(figure.mesh) : buildDressForm(figure), figure);
    const mesh = shade(new Mesh(posed.geometry));
    mesh.name = 'dress-form';
    this.root.add(mesh);
    this.form = { mesh, posed };
    this.body = null;
    this.trailing = figure.grounded ? { start: createFrames(figure), shown: createFrames(figure) } : null;
    this.applyMaterials();
    scenePoint(figure, ORIGIN, this.root.position);
    this.floor.visible = figure.grounded;
    // 翻领的绑定姿态即版型姿态（在版型姿态下生成）
    bind(this.skeleton, patternFrames(figure));
    return (this.bound = createFrames(figure));
  }

  setMaterials(materials: GarmentMaterials): void {
    this.materials = materials;
    this.applyMaterials();
  }

  /** 蒙皮和布面每帧都会改变包围球。只在点按时重算，并用人台、凳子等遮挡背后的衣服。 */
  pickCloth(ray: Raycaster) {
    const meshes: Mesh[] = [];
    this.root.traverseVisible((node) => {
      if (!(node instanceof Mesh)) return;
      if (node instanceof SkinnedMesh || node instanceof InstancedMesh) node.computeBoundingSphere();
      meshes.push(node);
    });
    const [hit] = ray.intersectObjects(meshes, false);
    return hit?.object === this.cloth && hit.face?.materialIndex === 0 ? hit : null;
  }

  /** 有腿的人台跟着布料的进度走，镜头取景也要用同一帧的骨架。 */
  get shownPose(): TorsoFrames | null {
    return this.wearing && this.trailing ? this.trailing.shown : null;
  }

  /** 有衣服可以显示 */
  get dressed(): boolean {
    return this.wearing;
  }

  set visible(v: boolean) {
    this.shown = v;
    this.root.visible = v && this.wearing;
  }

  /** 脱下衣服：Worker 生成下一件期间不显示，人台随第一帧衣服一起出现 */
  undress(): void {
    this.wearing = false;
    this.root.visible = false;
  }

  /** 换一件衣服 */
  wear({ room, index, parts, uv, joints, weights, lineIds, sheet, trims }: DressedGarment, clothColor = CLOTH_COLOR): void {
    this.body = new BodyShape(this.bound.figure, room);
    for (const mesh of [this.collar, this.buttons, this.shanks]) {
      if (!mesh) continue;
      mesh.removeFromParent();
      mesh.geometry.dispose();
      if (mesh instanceof InstancedMesh) mesh.dispose();
    }
    this.cloth.geometry.dispose();
    this.cloth.geometry = surfaceGeometry(index, parts, uv, { joints, weights }, lineIds, clothColor);
    this.wearing = false;
    this.seams.draw(sheet);
    this.collar = trims.collar && skinned(collarGeometry(trims.collar, clothColor), this.skeleton);
    this.buttonVertices = trims.buttons;
    this.anchors = trims.anchors;
    this.buttons = trims.buttons.length ? buttonInstances(buttonGeometry(), trims.buttons.length) : null;
    this.shanks = trims.anchors.length ? buttonInstances(new CylinderGeometry(SHANK_RADIUS, SHANK_RADIUS, 1, 12), trims.anchors.length) : null;
    for (const mesh of [this.collar, this.buttons, this.shanks]) if (mesh) this.clothes.add(mesh);
    this.applyMaterials();
  }

  /** 模拟出的一帧衣服：形状，以及它对应的姿态（衣服的绑定姿态）。站姿重置和抓取时立即显示，其他帧从当前形状平滑过渡 */
  show({ positions, normals, pose }: DressedFrame, immediate = false): void {
    const { geometry } = this.cloth;
    const { skinIndex, skinWeight } = geometry.attributes;
    const carry = this.wearing && !immediate ? new LinearBlendSkin(this.bound, skinIndex.array, skinWeight.array) : null;
    readPose(pose, this.bound);
    if (this.trailing) copyFrames(carry ? this.trailing.shown : this.bound, this.trailing.start);
    carry?.setPose(this.bound);
    this.morphs[0].aim(geometry, positions, carry);
    this.morphs[1].aim(geometry, normals, carry);
    // 下一帧大约也要这么久才到：到时正好过渡完
    this.duration = carry ? Math.min(this.elapsed, MAX_MORPH) : 0;
    this.elapsed = 0;
    bind(this.clothSkeleton, this.bound);
    this.wearing = true;
    this.root.visible = this.shown;
  }

  /** 定格落在完整求解帧上，避免画面停在两帧之间而存档记住了后一帧。 */
  finishFrame(seatHeight: number): void {
    if (this.wearing) this.update(this.bound, this.duration, seatHeight);
  }

  /** 每帧调用，dt 为经过的时间（秒）：人台摆成当前姿态，衣服、翻领随骨骼走，褶子继续过渡，纽扣放到所钉的顶点上 */
  update(frames: TorsoFrames, dt: number, seatHeight: number): void {
    const left = this.duration > 0 ? Math.max(1 - (this.elapsed + dt) / this.duration, 0) : 0;
    if (this.trailing) {
      const { start, shown } = this.trailing;
      frames = left ? interpolateFrames(start, this.bound, 1 - left, shown) : copyFrames(this.bound, shown);
    }
    if (this.body) this.form.posed.update(this.body, frames);
    this.bones.forEach((bone, j) => {
      bone.quaternion.copy(frames.q[j]);
      bone.position.copy(frames.p[j]);
    });
    this.stool.place(visibleStoolHeight(frames, seatHeight), frames.board);
    if (this.elapsed <= this.duration) {
      for (const morph of this.morphs) morph.write(this.cloth.geometry, left);
    }
    this.elapsed += dt;
    if (!this.buttons || !this.wearing) return;
    this.root.updateMatrixWorld();
    const { position: at, normal: along } = this.cloth.geometry.attributes;
    this.buttonVertices.forEach((v, b) => {
      // 纽扣的轴（圆柱的 Y 轴）沿布料法线，略浮在布料外面
      this.cloth.applyBoneTransform(v, position.fromBufferAttribute(at, v));
      this.cloth.applyBoneTransform(v, normal.fromBufferAttribute(along, v).add(center.fromBufferAttribute(at, v)));
      normal.sub(position).normalize();
      if (this.shanks) {
        const anchor = this.anchors[b];
        this.cloth.applyBoneTransform(anchor, base.fromBufferAttribute(at, anchor));
        // 扣脚由内片穿过孔口，扣面在外片上。两层相对滑动时，扣脚的朝向也随之改变。
        axis.subVectors(position, base);
        scale.set(1, axis.length(), 1);
        center.lerpVectors(base, position, 0.5);
        this.shanks.setMatrixAt(b, matrix.compose(center, rotation.setFromUnitVectors(UP, axis.normalize()), scale));
      }
      position.addScaledVector(normal, BUTTON_LIFT);
      this.buttons!.setMatrixAt(b, matrix.compose(position, rotation.setFromUnitVectors(UP, normal), ONE));
    });
    this.buttons.instanceMatrix.needsUpdate = true;
    if (this.shanks) this.shanks.instanceMatrix.needsUpdate = true;
  }

  private applyMaterials(): void {
    if (!this.materials) return;
    const { cloth, belt, form } = this.materials;
    this.cloth.material = [cloth, belt];
    for (const mesh of [this.collar, this.buttons, this.shanks]) if (mesh) mesh.material = cloth;
    for (const mesh of [this.form.mesh, this.floor, ...this.stool.children]) mesh.material = form;
  }
}

/** 衣服的一项逐帧变化的顶点数据（位置或法线），从正显示的值线性过渡到新的值 */
class Morph {
  private target: Float32Array = new Float32Array();
  /** 过渡开始时与 target 之差 */
  private gap: Float32Array = new Float32Array();

  constructor(private readonly name: 'position' | 'normal') {}

  /** 改为过渡到 target。carry：把正显示的值带到 target 所在的姿态；为 null 时不过渡 */
  aim(geometry: BufferGeometry, target: Float32Array, carry: LinearBlendSkin | null): void {
    this.target = target;
    if (this.gap.length !== target.length) this.gap = new Float32Array(target.length);
    if (!carry) {
      this.gap.fill(0);
      return;
    }
    const { gap } = this, shown = geometry.getAttribute(this.name).array;
    for (let o = 0; o < target.length; o += 3) {
      carry.apply(o / 3, shown[o], shown[o + 1], shown[o + 2], this.name === 'normal', gap, o);
      for (let k = o; k < o + 3; k++) gap[k] -= target[k];
    }
  }

  /** 写入顶点数据。left：过渡还剩多少（1 → 0） */
  write(geometry: BufferGeometry, left: number): void {
    const { target, gap } = this;
    const attribute = geometry.getAttribute(this.name) as BufferAttribute;
    const out = attribute.array as Float32Array;
    for (let k = 0; k < out.length; k++) out[k] = target[k] + gap[k] * left;
    attribute.needsUpdate = true;
  }
}

/** 圆凳：凳面和凳身共用目标高度，底部始终贴着地台。 */
class Stool extends Group {
  declare children: Mesh[];
  private readonly disc = support(STOOL);
  private readonly board: Mesh;
  private readonly column: Mesh;

  constructor() {
    super();
    const column = new CylinderGeometry(STOOL.radius, STOOL.radius, 1, 96, 1, true).translate(0, -0.5, 0);
    column.deleteAttribute('uv');
    paint(column, DRESS_FORM_COLOR);
    this.column = shade(new Mesh(column));
    const top = new RoundedBoxGeometry(BOARD.width, BOARD.height, BOARD.depth, 3, BOARD.round);
    top.deleteAttribute('uv');
    paint(top, DRESS_FORM_COLOR);
    this.board = shade(new Mesh(top));
    this.board.position.y = -BOARD.height / 2;
    this.add(this.disc, this.board, this.column);
  }

  place(height: number, board: boolean): void {
    this.visible = height > 0;
    if (!this.visible) return;
    this.position.set(0, height, board ? BOARD.z : STOOL.z);
    this.disc.visible = !board;
    this.board.visible = board;
    const thickness = board ? BOARD.height : STOOL.round;
    this.column.position.y = -thickness;
    this.column.scale.y = height - thickness;
  }
}

/** 地台和凳面共用的圆盘，顶面在 y = 0，上沿倒圆角。 */
function support({ radius, round, height = round }: { radius: number; round: number; height?: number }): Mesh {
  const corner = Array.from({ length: 7 }, (_, k) => {
    const a = (k / 6) * (Math.PI / 2);
    return new Vector2(radius - round + round * Math.cos(a), -round + round * Math.sin(a));
  });
  const profile = [new Vector2(0, -height)];
  if (height > round) profile.push(new Vector2(radius, -height));
  const geometry = new LatheGeometry([...profile, ...corner, new Vector2(0, 0)], 96);
  geometry.deleteAttribute('uv');
  paint(geometry, DRESS_FORM_COLOR);
  return shade(new Mesh(geometry));
}

/** 骨架的绑定姿态 */
function bind(skeleton: Skeleton, { p, q }: TorsoFrames): Skeleton {
  skeleton.boneInverses.forEach((m, j) => m.compose(p[j], q[j], ONE).invert());
  return skeleton;
}

/** 按蒙皮跟随骨骼的网格（人体空间） */
function skinned(geometry: BufferGeometry, skeleton: Skeleton): SkinnedMesh {
  const mesh = shade(new SkinnedMesh(geometry));
  mesh.frustumCulled = false;
  mesh.bind(skeleton, new Matrix4());
  return mesh;
}

function setSkin(geometry: BufferGeometry, { joints, weights }: SkinWeights): void {
  geometry.setAttribute('skinIndex', new Uint16BufferAttribute(joints, INFLUENCES));
  geometry.setAttribute('skinWeight', new BufferAttribute(weights, INFLUENCES));
}

function collarGeometry(trim: SkinnedTrim, clothColor: string): BufferGeometry {
  const geometry = new BufferGeometry();
  geometry.setIndex(new BufferAttribute(trim.index, 1));
  geometry.setAttribute('position', new BufferAttribute(trim.positions.slice(), 3));
  geometry.setAttribute('uv', new BufferAttribute(trim.uv, 2));
  setSkin(geometry, trim);
  geometry.computeVertexNormals();
  paint(geometry, clothColor);
  geometry.setAttribute(PART_ATTRIBUTE, new BufferAttribute(new Float32Array(geometry.attributes.position.count).fill(FABRIC_ID), 1));
  return geometry;
}

/** 纽扣：半径、厚度，浮在布料外的距离（米） */
const BUTTON_LIFT = 0.0015;
/** 衣身默认米白，配件各自着色。纽扣深一些（贝壳扣的灰褐），看得出扣子；皮带是棕色皮革配深色牛角扣；布腰带用灰蓝，与衣身分得开 */
const CLOTH_COLOR = '#d9d4ca';
const PART_COLORS = { sash: '#8b95a3', leather: '#8a7058', horn: '#4b3f36' };
const BUTTON_COLOR = '#c3bcb1';

function buttonGeometry(): BufferGeometry {
  // 扣面和四个穿线孔一起挤出，外缘与孔口都倒圆。所有扣子共用这一份几何体。
  const bevel = 0.00028;
  const disc = new Shape();
  disc.absarc(0, 0, BUTTON_RADIUS - bevel, 0, Math.PI * 2, false);
  for (const x of [-0.0013, 0.0013]) {
    for (const y of [-0.0013, 0.0013]) {
      const hole = new Path();
      hole.absarc(x, y, 0.00072, 0, Math.PI * 2, true);
      disc.holes.push(hole);
    }
  }
  const depth = BUTTON_THICKNESS - 2 * bevel;
  const geometry = new ExtrudeGeometry(disc, { depth, bevelThickness: bevel, bevelSize: bevel, bevelSegments: 3, curveSegments: 14 });
  geometry.translate(0, 0, -depth / 2).rotateX(-Math.PI / 2);
  return geometry;
}

function buttonInstances(geometry: BufferGeometry, count: number): InstancedMesh {
  paint(geometry, BUTTON_COLOR);
  geometry.setAttribute(PART_ATTRIBUTE, new BufferAttribute(new Float32Array(geometry.attributes.position.count).fill(BUTTON_ID), 1));
  // 没有 UV 的部件取缝线贴图原点处的空白
  geometry.deleteAttribute('uv');
  return shade(new InstancedMesh(geometry, undefined, count));
}

/** 投射、接收阴影 */
function shade<T extends Mesh>(mesh: T): T {
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

/** 衣服的几何体：三角形与 UV 固定，顶点逐帧更新（顶点色：材质与人台共用，颜色写在顶点上） */
function surfaceGeometry(index: Uint32Array, parts: GarmentPart[], uv: Float32Array, skin: SkinWeights, lineIds: Float32Array, clothColor = CLOTH_COLOR): BufferGeometry {
  const geometry = new BufferGeometry();
  geometry.setIndex(new BufferAttribute(index, 1));
  geometry.setAttribute('uv', new BufferAttribute(uv, 2));
  const size = (uv.length / 2) * 3;
  for (const name of ['position', 'normal']) geometry.setAttribute(name, new BufferAttribute(new Float32Array(size), 3));
  setSkin(geometry, skin);
  // 布和布腰带用衣服的材质，皮带用皮革的（applyMaterials 中的顺序）
  const colors = new BufferAttribute(new Float32Array(size), 3), ids = new BufferAttribute(new Float32Array(uv.length / 2), 1);
  parts.forEach(({ material, start, count }, id) => {
    geometry.addGroup(start, count, material === 'cloth' || material === 'sash' ? 0 : 1);
    const { r, g, b } = new Color(material === 'cloth' ? clothColor : PART_COLORS[material]);
    for (const v of index.subarray(start, start + count)) {
      colors.setXYZ(v, r, g, b);
      ids.setX(v, id === 0 ? FABRIC_ID : id);
    }
  });
  geometry.setAttribute('color', colors);
  ids.array.set(lineIds);
  geometry.setAttribute(PART_ATTRIBUTE, ids);
  return geometry;
}

/** 整个几何体涂成一种颜色 */
function paint(geometry: BufferGeometry, color: string): void {
  const { count } = geometry.getAttribute('position');
  const c = new Color(color);
  const colors = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) c.toArray(colors, i * 3);
  geometry.setAttribute('color', new BufferAttribute(colors, 3));
}

/** 褶子过渡最多用这么久（秒）：布料停下又动起来时，上一帧已是很久以前 */
const MAX_MORPH = 0.15;

const ORIGIN = new Vector3();
const ONE = new Vector3(1, 1, 1);
const UP = new Vector3(0, 1, 0);
const base = new Vector3();
const axis = new Vector3();
const scale = new Vector3();
const normal = new Vector3();
const center = new Vector3();
const position = new Vector3();
const rotation = new Quaternion();
const matrix = new Matrix4();
