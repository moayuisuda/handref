/**
 * 布料是否已经静止：每隔 window 帧把各点位置与上一个检查点比较，位移小于 drift 即为静止。
 * 按一段时间的净位移而不是逐帧位移判断：布料挤在腋下等处时，约束互相拉扯会留下零点几毫米的来回抖动，
 * 看不出来，逐帧位移却永远降不到阈值以下。
 */
export interface RestRule {
  window: number;
  /** 整件布的位移怎么算（米） */
  measure(now: Float32Array, before: Float32Array): number;
  drift: number;
  /** 人台不动这么多帧后无论如何都算静止 */
  most: number;
}

/** 动得最多的一点，只看一个坐标 */
const furthest: RestRule['measure'] = (now, before) => {
  let moved = 0;
  for (let i = 0; i < now.length; i++) moved = Math.max(moved, Math.abs(now[i] - before[i]));
  return moved;
};

/** 各点的均方根 */
const typical: RestRule['measure'] = (now, before) => {
  let sum = 0;
  for (let i = 0; i < now.length; i++) sum += (now[i] - before[i]) ** 2;
  return Math.sqrt((3 * sum) / now.length);
};

/**
 * 衣服被夹在手与腰之间（叉腰）时，夹住的那一小块布可能一直有几毫米的抖动，姿势不变时继续模拟只会让它一直抖、一直占用计算。
 * 人台停下约 2 秒后布料已基本稳定，再往后只剩看不出来的缓慢滑移
 */
export const AT_REST: RestRule = { window: 30, measure: furthest, drift: 1e-3, most: 150 };
/** 大致停住：个别点还在抖，整件布已经垂到位。量过各件衣服，还在垂落时超过 1 厘米，停住后只有一到四毫米 */
export const NEARLY_AT_REST: RestRule = { window: 15, measure: typical, drift: 4e-3, most: 150 };

export class RestDetector {
  private checkpoint: Float32Array | null = null;
  /** 距上一个检查点过了多少帧 */
  private frames = 0;
  /** 距上次唤醒模拟了多少帧 */
  awake = 0;
  /** 已静止：调用方停止模拟，直到 wake */
  asleep = false;

  constructor(private readonly rule: RestRule) {}

  /** 人台动了、换了衣服：重新开始观察 */
  wake(): void {
    this.asleep = false;
    this.checkpoint = null;
    this.frames = 0;
    this.awake = 0;
  }

  /** 每模拟一帧调用一次 */
  observe(positions: Float32Array): void {
    const { window, measure, drift, most } = this.rule;
    if (++this.awake >= most) this.asleep = true;
    if (++this.frames < window && this.checkpoint) return;
    this.frames = 0;
    if (this.checkpoint) {
      if (measure(positions, this.checkpoint) < drift) this.asleep = true;
      this.checkpoint.set(positions);
    } else this.checkpoint = positions.slice();
  }
}
