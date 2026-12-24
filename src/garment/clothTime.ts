/** 子步长（秒）：小步长的 XPBD 每步只做少量迭代，比大步长多次迭代更稳、更硬（Macklin 2019「Small Steps」） */
export const SUBSTEP = 1 / 600;
/** 一帧最多的子步数：掉帧时宁可慢放也不让一帧的计算量继续增大 */
export const MAX_SUBSTEPS = 12;
/** 拖动时为手的动作预留的速度（米/秒）。布静止时也要提前查找抓点将经过的区域。 */
export const GRIP_SPEED = 0.8;

/** 给出 dt 秒时，step 实际模拟的时长（秒）：整数个子步，掉帧时不超过 MAX_SUBSTEPS 个 */
export function stepDuration(dt: number): number {
  return Math.min(Math.max(Math.round(dt / SUBSTEP), 1), MAX_SUBSTEPS) * SUBSTEP;
}
