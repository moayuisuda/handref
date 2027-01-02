import { Vector3 } from 'three';
import { vertexNormals } from '../math/normals';
import type { PartSet } from '../torso/partSet';
import { BodyShape, limbCones } from '../torso/bodyShape';
import { TORSO_CHILD, type TorsoFrames } from '../torso/skeleton';
import { LinearBlendSkin } from '../torso/skinning';
import type { ClothGpu } from './clothGpu';
import { ClothSolver } from './ClothSolver';
import type { Tempo } from './clothTime';
import type { Fabric } from './garments';
import { patternId, type GarmentMesh } from './pattern';
import { RestDetector, type RestRule } from './RestDetector';
import { smoothSkirt } from './skirtDrape';
import { Wind, type WindState } from './Wind';

/**
 * 后挡允许布陷进人台的深度（米）：叉腰时手腕压着腰，夹在中间的衣身要让进去一些；
 * 小于手腕的半径（2.2cm），布越不过手臂的中线
 */
const BACKSTOP_DEPTH = 0.015;
/** 没有后挡的点（裙子）可以往里移动这么多（米）：比人台还大，等于不限 */
const NO_BACKSTOP = 10;
/** 穿在人台上的一张求解网格 */
export interface WornInput {
  mesh: GarmentMesh;
  fabric: Fabric;
  tempo: Tempo;
  /** 什么时候算停稳 */
  rest: RestRule;
  /** 解开的扣子的钉扣点 */
  open: ReadonlySet<number>;
  /** 布分开包住的肢体（limbContact.ts） */
  wrapped: PartSet;
  /** 领面的第一个布点 */
  collarStart: number;
  /** 受风的三角形：里片被面布挡着 */
  windward: Uint32Array;
}

/**
 * 一张求解网格连同人台对它的牵引：锚点、后挡、袖头的滑动方向按蒙皮跟随骨骼，再交给求解器推进。
 * 同一件衣服的粗、细两张网格各有一份（ClothSimulation）
 */
export class WornCloth {
  readonly mesh: GarmentMesh;
  readonly solver: ClothSolver;
  readonly rest: RestDetector;
  /** 网格的编号（patternId） */
  readonly pattern: number;
  /** 布料碰撞用的人台形体，姿态为最近提交的一帧的姿态 */
  readonly body: BodyShape;
  private readonly skin: LinearBlendSkin;
  private readonly guards: Guards;
  /** 腰带处的固定点，与穿好时离躯干多远（米） */
  private readonly girded: { at: number; distance: number }[];
  private readonly wind: Wind;
  private readonly windward: Uint32Array;

  constructor(gpu: ClothGpu, { mesh, fabric, tempo, rest, open, wrapped, collarStart, windward }: WornInput) {
    const { bind, figure } = mesh;
    this.mesh = mesh;
    this.rest = new RestDetector(rest);
    this.pattern = patternId(mesh);
    this.guards = guards(mesh, bind, fabric.thickness, 3 * collarStart);
    this.solver = new ClothSolver(gpu, { ...mesh, wrapped, collarStart, fabric, open, tempo, grounded: figure.grounded, limbs: limbCones(figure).length, backstop: this.guards.depth });
    // 人台从版型姿态开始（衣服就是在这个姿态下做的）：第一帧的移动也按连续碰撞扫过去
    this.body = new BodyShape(figure, this.solver.room).setPose(bind);
    this.skin = new LinearBlendSkin(bind, mesh.joints, mesh.weights).setPose(bind);
    const { anchors, pinned } = mesh, { trunk } = this.body.parts;
    this.girded = mesh.sash === undefined ? [] : Array.from(pinned.keys()).filter((v) => pinned[v]).map((v) => {
      const at = 3 * v;
      return { at, distance: this.body.distance(anchors[at], anchors[at + 1], anchors[at + 2], trunk) };
    });
    this.wind = new Wind(fabric.density, mesh.positions.length);
    this.windward = windward;
  }

  /** 人台直接摆成这个姿态，不带着布走 */
  place(frames: TorsoFrames): void {
    this.body.setPose(frames);
    this.skin.setPose(frames);
  }

  /** 换成这份停着的布形，人台已经在 frames */
  lay(positions: Float32Array, frames: TorsoFrames): void {
    this.place(frames);
    this.solver.positions.set(positions);
    this.solver.reset(frames.stool, true);
  }

  /** 人台这一帧对各点的牵引：版型姿态下的位置、方向按蒙皮权重跟随骨骼，布从现在的位置被骨骼带着走 */
  pull(frames: TorsoFrames): void {
    this.place(frames);
    const { skin, guards, mesh: { anchors: rest }, solver: { anchors, start: x } } = this;
    for (let o = 0; o < rest.length; o += 3) {
      skin.apply(o / 3, rest[o], rest[o + 1], rest[o + 2], false, anchors.position, o);
      skin.carry(o / 3, x[o], x[o + 1], x[o + 2], anchors.carried, o);
    }
    this.gird();
    skinDirections(guards.normals, skin, anchors.normal);
    skinDirections(guards.slide, skin, anchors.slide);
  }

  /**
   * 腰带绕在身体外面，底下还压着几层布。扭腰、弯腰时躯干的表面与蒙皮变形得不一样，腰带会陷进去，
   * 夹在里面的布没有地方，只能穿出来。所以它离躯干不近于穿好的时候；各层原来隔多远还隔多远，里外次序不变
   */
  private gird(): void {
    const { body, girded, solver: { anchors: { position: p, carried }, start: x } } = this;
    for (const { at, distance } of girded) {
      const d = body.distance(p[at], p[at + 1], p[at + 2], body.parts.trunk);
      if (d >= distance) continue;
      body.gradient(p[at], p[at + 1], p[at + 2], body.parts.trunk, slope);
      slope.multiplyScalar((distance - d) / slope.lengthSq());
      for (let k = 0; k < 3; k++) {
        p[at + k] += slope.getComponent(k);
        carried[at + k] = p[at + k] - x[at + k];
      }
    }
  }

  /** 风，以及入座时顺裙摆的手，推在各点上的力。duration：这一帧的时长 */
  blow(wind: WindState, duration: number, seating: TorsoFrames | null): void {
    const { start: positions, velocity, push } = this.solver;
    const cloth = { positions, velocity, push };
    this.wind.blow(wind, duration, cloth, this.windward);
    if (seating) smoothSkirt(seating, cloth);
  }
}

/** 各点的限位（ClothSolver）在版型姿态下的样子，随蒙皮跟随人台 */
interface Guards {
  /** 后挡的方向：衣服的外法线 */
  normals: Float32Array;
  /** 沿后挡的反方向最多移动的距离（米） */
  depth: Float32Array;
  /** 袖头滑动的方向（小臂指向肘），其余各点为 0 */
  slide: Float32Array;
}

/**
 * 一般的点不能陷进人台太深。袖头是扣好的一圈，比手小：人台没有手，所以限制它只能从原来的位置往肘滑，
 * 并且各点留在手臂自己的这一侧，小臂始终套在圈里——不然袖头一歪，光秃的手腕就从圈里脱出来
 */
function guards({ positions, index, clearance, cuff, joints }: GarmentMesh, pattern: TorsoFrames, thickness: number, bodiceLength: number): Guards {
  const slide = new Float32Array(positions.length);
  const depth = clearance.map((c, i) => Math.min(Math.max(c, 0) + (cuff[i] ? -thickness : BACKSTOP_DEPTH), NO_BACKSTOP));
  for (let i = 0; i < cuff.length; i++) {
    if (!cuff[i]) continue;
    // 权重最大的关节排在第一个（BodyShape.skin），袖头上是肘
    const elbow = joints[i * 4];
    forearm.subVectors(pattern.p[elbow], pattern.p[TORSO_CHILD[elbow]]).normalize().toArray(slide, i * 3);
  }
  const normals = vertexNormals(positions, index, new Float32Array(positions.length));
  // 领面从领座向外翻下后，裁片正面朝向衣身。后挡仍应向人体外侧推。
  for (let o = bodiceLength; o < normals.length; o++) normals[o] *= -1;
  return { normals, depth, slide };
}

/** 各点的方向按蒙皮权重跟随人台的骨骼，保持单位长（没有方向的点为 0） */
function skinDirections(directions: Float32Array, skin: LinearBlendSkin, out: Float32Array): void {
  for (let o = 0; o < directions.length; o += 3) {
    skin.apply(o / 3, directions[o], directions[o + 1], directions[o + 2], true, out, o);
    const length = Math.sqrt(out[o] ** 2 + out[o + 1] ** 2 + out[o + 2] ** 2) || 1;
    for (let k = 0; k < 3; k++) out[o + k] /= length;
  }
}

const forearm = new Vector3(), slope = new Vector3();
