import { Vector3 } from 'three';
import type { BodyShape } from '../torso/bodyShape';

/** 判断一帧内碰不碰得到时额外留的余量（米）：覆盖一帧内的加速与约束的推动 */
const SLACK = 0.003;
/** 每帧筛选附近人台基本形的范围（米，布料厚度之外）：覆盖一帧内布料与人台的相对移动 */
const REACH = 0.04;

/**
 * 本帧会碰到人台的点及人台在它附近的切平面：人台在一帧的子步之间不动，每帧在各点处求一次距离与法线，
 * 子步中按切平面线性近似。一帧内的移动只有几毫米，远小于人台的曲率半径
 */
export class BodyContacts {
  /** 各点本帧接触的人台部位掩码，0 表示无接触。细分布面沿用同一组部位。 */
  readonly touched: Uint32Array;
  /** 切平面（每点 4 个数）：外法线与偏移，离人台的距离 = normal·x + offset + (1 − t)·normal·sweep，t 为子步在一帧中的位置 */
  readonly planes: Float32Array<ArrayBuffer>;
  /** 每点 4 个数：那里的人台表面在一帧内的位移 sweep、会不会碰到（0 或 1） */
  readonly sweeps: Float32Array<ArrayBuffer>;

  /** thickness：布料厚度；push：自碰撞一帧里最多把布推开多远（米） */
  constructor(
    private readonly pinned: Uint8Array,
    private readonly thickness: number,
    private readonly push: number,
  ) {
    this.touched = new Uint32Array(pinned.length);
    this.planes = new Float32Array(pinned.length * 4);
    this.sweeps = new Float32Array(pinned.length * 4);
  }

  /**
   * 找出本帧（dt 秒）可能碰到人台的点。x、v：各点的位置与速度。离人台的间隙（减去厚度）大于本帧人台附近部分的移动量、这一点自身的移动量
   * 与自碰撞的推开量（至多最小距离）之和的点，这一帧内碰不到，跳过：衣服静止、人台不动时，只有贴着人台的点需要逐子步检查。
   *
   * 切平面取在这一帧开始时布料相对人台的位置（点随最近的骨骼带到本帧姿态，BodyShape.carry），子步中随人台的移动扫过去，
   * 即连续碰撞：人台在帧与帧之间是跳变的，帧率低、动作快时前臂一帧移动好几厘米，只按本帧姿态求，
   * 一帧前在手臂外侧的布已在手臂里面过半，会从另一侧被推出去，袖子从此挂在手臂后面
   */
  find(body: BodyShape, x: Float32Array, v: Float32Array, dt: number, gripSpeed: number): void {
    const { pinned, thickness, touched, planes, sweeps } = this;
    const stationary = body.stationary;
    for (let i = 0; i < pinned.length; i++) {
      const o = i * 3;
      touched[i] = sweeps[i * 4 + 3] = 0;
      if (pinned[i]) continue;
      const start = stationary ? carried.fromArray(x, o) : body.carry(x[o], x[o + 1], x[o + 2], thickness + REACH, carried);
      if (!start) continue;
      body.sample(start.x, start.y, start.z, thickness + REACH, sample);
      const { mask, distance: d } = sample;
      if (!mask) continue;
      const speed = Math.sqrt(v[o] * v[o] + v[o + 1] * v[o + 1] + v[o + 2] * v[o + 2]);
      if (d - thickness > body.moved(mask) + Math.max(speed, gripSpeed) * dt + this.push + SLACK) continue;
      const n = body.normal(start.x, start.y, start.z, mask, normal);
      touched[i] = mask;
      sweeps[i * 4 + 3] = 1;
      // 帧开始时（t = 0，点还在 x）距离为 d；帧结束时人台到位，平面相对 x 移过 start − x
      n.toArray(planes, i * 4);
      planes[i * 4 + 3] = d - n.dot(start);
      sweeps[i * 4] = start.x - x[o];
      sweeps[i * 4 + 1] = start.y - x[o + 1];
      sweeps[i * 4 + 2] = start.z - x[o + 2];
    }
  }

  /**
   * 人台顶着布走的部分补进 carried（各点这一帧预计被人台带着走多远）：锚点带着走得不够的，沿外法线补足。
   * 自碰撞按预计的位移找接触、限制每步能走多远（contactSolve.wgsl）。裙子的锚点在腰上，抬腿时不随腿动，
   * 不补的话膝盖推过来时布被限在原地，腿从布里穿过去
   */
  lead(carried: Float32Array): void {
    const { touched, planes: n, sweeps } = this;
    for (let i = 0; i < touched.length; i++) {
      if (!touched[i]) continue;
      const a = i * 4, o = i * 3;
      const short = (sweeps[a] - carried[o]) * n[a] + (sweeps[a + 1] - carried[o + 1]) * n[a + 1] + (sweeps[a + 2] - carried[o + 2]) * n[a + 2];
      if (short > 0) for (let k = 0; k < 3; k++) carried[o + k] += n[a + k] * short;
    }
  }
}

const sample = { mask: 0, distance: 0 };
const normal = new Vector3();
const carried = new Vector3();
