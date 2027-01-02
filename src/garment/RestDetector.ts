/**
 * 布料是否已经静止：每隔 window 秒把各点位置与上一个检查点比较，整件布位移的均方根小于 drift 即为静止。
 * 按一段时间的净位移而不是逐帧位移判断：布料挤在腋下等处时，约束互相拉扯会留下来回的抖动，逐帧位移永远降不到阈值以下。
 * 也不看动得最多的那一点：被手夹住的一小块布可能一直有几毫米的抖动，继续模拟只会让它一直抖、一直占用计算。
 */
export interface RestRule {
  /** 秒 */
  window: number;
  /** 米 */
  drift: number;
  /** 人台不动这么多秒后无论如何都算静止 */
  most: number;
}

/** 停住：每帧只剩看不出的几十微米 */
export const AT_REST: RestRule = { window: 0.5, drift: 1e-3, most: 2.5 };
/** 大致停住，可以换到细网格上：还在垂落时四分之一秒超过 1 厘米，停住后不到两毫米 */
export const NEARLY_AT_REST: RestRule = { window: 0.25, drift: 2e-3, most: 2.5 };
/** 细网格收尾：大的形状粗网格已经摆好，只差更细的褶子 */
export const FINISHED: RestRule = { window: 0.16, drift: 1e-3, most: 0.5 };

export class RestDetector {
  private checkpoint: Float32Array | null = null;
  /** 距上一个检查点多久（秒） */
  private since = 0;
  /** 距上次唤醒模拟了多久（秒） */
  awake = 0;
  /** 已静止：调用方停止模拟，直到 wake */
  asleep = false;

  constructor(private readonly rule: RestRule) {}

  /** 人台动了、换了衣服：重新开始观察 */
  wake(): void {
    this.asleep = false;
    this.checkpoint = null;
    this.since = 0;
    this.awake = 0;
  }

  /** 每模拟一帧调用一次，duration 为这一帧模拟了多久（秒） */
  observe(positions: Float32Array, duration: number): void {
    const { window, drift, most } = this.rule;
    this.awake += duration;
    this.since += duration;
    if (this.awake >= most) this.asleep = true;
    if (this.since < window && this.checkpoint) return;
    this.since = 0;
    if (this.checkpoint) {
      let sum = 0;
      for (let i = 0; i < positions.length; i++) sum += (positions[i] - this.checkpoint[i]) ** 2;
      if (3 * sum < drift ** 2 * positions.length) this.asleep = true;
      this.checkpoint.set(positions);
    } else this.checkpoint = positions.slice();
  }
}
