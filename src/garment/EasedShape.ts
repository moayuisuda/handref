/** 每帧向目标靠近多少：约 0.2 秒走完大半，差得越少越慢，自然停住 */
const EASE = 0.1;
/** 各点离目标都不到这么远（米）就算到了 */
const ARRIVED = 1e-4;

/**
 * 显示的布形与求解结果之间的过渡。换粗、细网格时，求解的布形会在几十帧里挪几毫米，细网格上还带着抖动，
 * 照实画出来就是布停下之后又动、动到一半突然定住。
 */
export class EasedShape {
  /** 显示的减去求解的；没有过渡时为 null */
  private gap: Float32Array | null = null;

  /** 还没走到 */
  get easing(): boolean {
    return this.gap !== null;
  }

  /** 不再过渡，直接显示求解的布形 */
  settle(): void {
    this.gap = null;
  }

  /** 求解的布形从 from 换成了 to，显示的从 from 慢慢走过去 */
  depart(from: Float32Array, to: Float32Array): void {
    const gap = this.gap ?? new Float32Array(to.length);
    for (let i = 0; i < to.length; i++) gap[i] += from[i] - to[i];
    this.gap = gap;
  }

  /** 换了网格，差值换算到新的布点上 */
  convert(change: (gap: Float32Array) => Float32Array): void {
    if (this.gap) this.gap = change(this.gap);
  }

  /** 求解的布形现在是 target，走一帧，返回这一帧显示的 */
  next(target: Float32Array): Float32Array {
    const { gap } = this;
    if (!gap) return target;
    const shown = new Float32Array(target.length);
    let far = 0;
    for (let i = 0; i < gap.length; i++) {
      gap[i] *= 1 - EASE;
      far = Math.max(far, Math.abs(gap[i]));
      shown[i] = target[i] + gap[i];
    }
    if (far < ARRIVED) this.gap = null;
    return shown;
  }
}
