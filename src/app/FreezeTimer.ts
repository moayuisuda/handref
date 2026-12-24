import type { AppState, Store } from '../state';

/**
 * 倒计时定格：点下后倒数若干秒，归零时定格当前追踪到的姿势。
 * 摆姿势时手腾不出来去点按钮，所以先点、再摆好，到点自动定格。
 * 倒数状态放在 store（tracking.countdown）里，面板按钮与画面上的大号数字都从那里读取。
 */
export class FreezeTimer {
  private timer = 0;

  /** freeze：在 store.update 的草稿上定格当前追踪到的手 */
  constructor(
    private readonly store: Store<AppState>,
    private readonly freeze: (draft: AppState) => void,
  ) {
    // 倒数途中停止了追踪、或已经定格（追踪中直接编辑手型会先定格），倒数就没有意义了
    store.subscribe((s) => {
      if (s.tracking.countdown !== null && (s.source !== 'camera' || s.tracking.frozen)) this.cancel();
    });
  }

  /** 面板按钮：倒数中 → 取消；已定格 → 恢复追踪；否则开始倒数 */
  press(): void {
    const { countdown, frozen } = this.store.get().tracking;
    if (countdown !== null) this.cancel();
    else if (frozen) this.store.update((s) => (s.tracking.frozen = false));
    else this.start();
  }

  private start(): void {
    this.store.update((s) => (s.tracking.countdown = s.tracking.timerSeconds));
    this.schedule();
  }

  private cancel(): void {
    window.clearTimeout(this.timer);
    this.store.update((s) => (s.tracking.countdown = null));
  }

  private schedule(): void {
    this.timer = window.setTimeout(() => this.tick(), 1000);
  }

  private tick(): void {
    const left = this.store.get().tracking.countdown! - 1;
    this.store.update((s) => {
      s.tracking.countdown = left > 0 ? left : null;
      if (left <= 0) this.freeze(s);
    });
    if (left > 0) this.schedule();
  }
}
