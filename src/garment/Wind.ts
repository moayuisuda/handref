import { MathUtils, Vector3 } from 'three';
import { vertexNormals } from '../math/normals';

/** 风：水平吹来，速度（米 / 秒）与吹来的方位（度，0 为人的正前方，90 为人的左侧） */
export interface WindState {
  speed: number;
  azimuth: number;
}

const LEFT = 90;
export const DEFAULT_WIND: WindState = { speed: 2.5, azimuth: LEFT };
export const CALM: WindState = { speed: 0, azimuth: LEFT };
export const WIND_SPEED = { min: 0, max: 6 };
/** 面板上可选的风向（从人的哪一侧吹来） */
export const WIND_FROM = [
  { id: 'front', azimuth: 0 },
  { id: 'left', azimuth: LEFT },
  { id: 'back', azimuth: 180 },
  { id: 'right', azimuth: -90 },
] as const;

/** 空气密度的一半乘阻力系数（kg/m³）：织物透气，比平板小 */
const DRAG = 0.4;
/** 阵风：风速忽大忽小的幅度（占平均风速），一阵风吹过的长度（米）；风向左右、上下摆动的幅度（弧度） */
const GUST = 0.45;
const GUST_LENGTH = 1.1;
const SWAY = 0.3;

/**
 * 风对布的推力。每帧在各点求一次：空气相对布的速度沿布面法线的分量，按平方成正比地推布（顺着布面吹的风不起作用）。
 * 布跟着风跑得越快推力越小，所以同时也是空气阻力，摆动会自己停下来。
 * 阵风是一串顺风推进的起伏：同一时刻各处风力不同，裙摆依次鼓起，而不是整片一起动
 */
export class Wind {
  private readonly normals: Float32Array<ArrayBuffer>;
  private time = 0;

  /** density：面料的面密度（kg/m²）；size：位置数组的长度 */
  constructor(
    private readonly density: number,
    size: number,
  ) {
    this.normals = new Float32Array(size);
  }

  /** 各点受风的加速度写入 cloth.push（米 / 秒²）。dt：这一步的时长 */
  blow({ speed, azimuth }: WindState, dt: number, { positions: x, velocity: v, push }: { positions: Float32Array; velocity: Float32Array; push: Float32Array }, index: Uint32Array): void {
    if (speed === 0) {
      push.fill(0);
      return;
    }
    this.time += dt;
    vertexNormals(x, index, this.normals);
    const { normals: n, time } = this;
    const from = MathUtils.degToRad(azimuth);
    // 吹去的方向与它的横向
    const along = new Vector3(-Math.sin(from), 0, -Math.cos(from)), across = new Vector3(-along.z, 0, along.x);
    for (let o = 0; o < x.length; o += 3) {
      const a = along.x * x[o] + along.z * x[o + 2], c = across.x * x[o] + across.z * x[o + 2];
      // 随风推进的相位；横向、上下也各有起伏，前后左右不同步
      const phase = ((a - speed * time) * 2 * Math.PI) / GUST_LENGTH;
      const gust = speed * (1 + GUST * (0.6 * Math.sin(phase + 1.7 * c) + 0.4 * Math.sin(1.83 * phase + 2.9 * c + 1.3)));
      const side = gust * SWAY * Math.sin(0.61 * phase + 2.3 * x[o + 1] + 0.7);
      const rise = gust * SWAY * Math.sin(1.27 * phase - 1.9 * c + 2.1);
      const rx = along.x * gust + across.x * side - v[o];
      const ry = rise - v[o + 1];
      const rz = along.z * gust + across.z * side - v[o + 2];
      const through = rx * n[o] + ry * n[o + 1] + rz * n[o + 2];
      const force = (DRAG * Math.abs(through) * through) / this.density;
      push[o] = n[o] * force;
      push[o + 1] = n[o + 1] * force;
      push[o + 2] = n[o + 2] * force;
    }
  }
}
