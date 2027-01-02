/** 一段模拟的节奏：每秒几个子步，每子步由神经优化器改进几次。开销相同时，步子长些、多迭代几次更接近平衡 */
export interface Tempo {
  rate: number;
  iterations: number;
}
/** 动作中，在粗网格上 */
export const MOTION: Tempo = { rate: 180, iterations: 4 };
/** 停稳后加密的那几帧：格子小了一半，步子也要短些才收得住 */
export const FINISH: Tempo = { rate: 300, iterations: 5 };

/** 每秒不到这么多帧时宁可慢放，也不让一帧的计算量继续增大 */
const SLOWEST = 45;
/** 一帧最多的子步数 */
export const maxSubsteps = ({ rate }: Tempo): number => Math.ceil(rate / SLOWEST);

/** 拖动时为手的动作预留的速度（米/秒）。布静止时也要提前查找抓点将经过的区域。 */
export const GRIP_SPEED = 0.8;

/** 给出 dt 秒时，step 实际模拟的时长（秒）：整数个子步，掉帧时不超过 maxSubsteps 个 */
export function stepDuration(dt: number, tempo = MOTION): number {
  return Math.min(Math.max(Math.round(dt * tempo.rate), 1), maxSubsteps(tempo)) / tempo.rate;
}
