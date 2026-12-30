/**
 * 布料是否已经静止：每隔 WINDOW 秒把各点位置与上一个检查点比较，最大位移小于 DRIFT 即为静止。
 * 按一段时间的净位移而不是逐帧位移判断：布料挤在腋下等处时，约束互相拉扯会留下零点几毫米的来回抖动，
 * 看不出来，逐帧位移却永远降不到阈值以下。
 * 人台不动 MAX_AWAKE 秒后无论如何都算静止：衣服被夹在手与腰之间（叉腰）时，夹住的那一小块布可能一直有几毫米的抖动，
 * 姿势不变时继续模拟只会让它一直抖、一直占用计算。人台停下约 2 秒后布料已基本稳定，再往后只剩看不出来的缓慢滑移。
 * 按模拟的时间而不是帧数算：设备慢时每帧推进得多，按帧数就要多算一截
 */
const WINDOW = 0.5;
const DRIFT = 1e-3;
const MAX_AWAKE = 2.5;

export class RestDetector {
  private checkpoint: Float32Array | null = null;
  /** 距上一个检查点、距唤醒各过了多少秒 */
  private elapsed = 0;
  private awake = 0;
  /** 已静止：调用方停止模拟，直到 wake */
  asleep = false;

  /** 人台动了、换了衣服：重新开始观察 */
  wake(): void {
    this.asleep = false;
    this.checkpoint = null;
    this.elapsed = 0;
    this.awake = 0;
  }

  /** 每模拟一帧调用一次，duration 为这一帧推进的时间（秒） */
  observe(positions: Float32Array, duration: number): void {
    this.awake += duration;
    this.elapsed += duration;
    if (this.awake >= MAX_AWAKE) this.asleep = true;
    if (this.elapsed < WINDOW && this.checkpoint) return;
    this.elapsed = 0;
    if (this.checkpoint) {
      let drift = 0;
      for (let i = 0; i < positions.length; i++) drift = Math.max(drift, Math.abs(positions[i] - this.checkpoint[i]));
      if (drift < DRIFT) this.asleep = true;
      this.checkpoint.set(positions);
    } else this.checkpoint = positions.slice();
  }
}
