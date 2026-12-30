import type { TorsoFrames } from '../torso/skeleton';
import { poseArrays, type ClothFailure, type ClothShape, type GpuProblem, type DressOptions, type ClothGrab, type ClothRequest, type ClothRestart, type ClothResponse, type Restore, type DressedFrame, type DressedGarment } from './clothProtocol';
import type { FabricTuning } from './garments';
import type { WindState } from './Wind';

/** Worker 的结果：衣服穿好后的站姿网格，之后每帧的形状 */
export interface ClothListener {
  grab(dt: number): ClothGrab | null;
  dressed(garment: DressedGarment, frame: DressedFrame, restored?: DressedFrame): void;
  stepped(frame: DressedFrame | null, immediate: boolean): void;
  unavailable(failure: ClothFailure): void;
  /** 改由 CPU 计算，默认精度随之改变，衣服要重新穿上 */
  software(problem: GpuProblem): void;
  /** 显卡设备丢失，衣服要重新穿上 */
  lost(): void;
}

/**
 * 主线程这一侧的布料模拟：把姿态发给 Worker（cloth.worker.ts），收到结果后交给 listener。
 * 同一时刻只有一帧在 Worker 中计算：上一帧没回来时不再发，期间经过的时间累计到下一帧，消息不会越积越多，
 * Worker 算得慢时模拟按它的速度推进（每帧的子步数有上限，即慢放），主线程照常渲染
 */
export class ClothClient {
  private worker: Worker | null = null;
  /** 当前这件衣服的编号：每次 dress 加一，丢弃之前那件的结果 */
  private id = 0;
  private standing: DressedFrame | null = null;
  /** 等着还原结果的，按发送的先后 */
  private restoring: ((frame: DressedFrame | null) => void)[] = [];
  private restarting: ClothRestart | null = null;
  /** 以发送时的抓取和重置状态决定回帧是否立即显示。收到结果时，手可能已经松开。 */
  private inFlight: 'immediate' | 'step' | null = null;
  /** 定格时不派发已积累的动作，也不显示刚返回的结果。 */
  held = false;
  private pending: Omit<Extract<ClothRequest, { type: 'step' }>, 'grab' | 'restart'> | null = null;

  constructor(private readonly listener: ClothListener) {}

  private open(): Worker {
    // 网址带 ?cpu 时不用显卡，在有 WebGPU 的设备上也能查看由 CPU 计算的效果。用线程的名字告诉 cloth.worker.ts
    const name = new URLSearchParams(location.search).has('cpu') ? 'cpu' : 'gpu';
    const worker = new Worker(new URL('./cloth.worker.ts', import.meta.url), { type: 'module', name });
    worker.onmessage = ({ data }: MessageEvent<ClothResponse>) => {
      if (this.worker === worker) this.receive(data);
    };
    worker.onerror = (event) => {
      if (this.worker === worker) this.failed(event.message || 'Worker script failed');
    };
    worker.onmessageerror = () => {
      if (this.worker === worker) this.failed('Cannot deserialize worker response');
    };
    return worker;
  }

  /** 脚本或通信失败时废弃整个线程。下次穿衣时创建新线程，旧消息不得结束新请求。 */
  private failed(detail: string): void {
    this.worker?.terminate();
    this.worker = null;
    this.receive({ type: 'unavailable', id: this.id, failure: { reason: 'worker', detail } });
  }

  /** 穿上一件衣服：网格生成好之前（dressed 回调之前）step 不发送 */
  async dress(options: DressOptions, saved: Promise<Restore | undefined>): Promise<void> {
    const id = ++this.id;
    this.standing = null;
    this.restarting = null;
    this.inFlight = null;
    this.pending = null;
    this.restoring = [];
    const restore = await saved;
    if (id === this.id) this.send({ type: 'dress', id, ...options, restore });
  }

  /** 换已穿好的衣服的软硬、折痕 */
  tune(tuning: FabricTuning): void {
    this.send({ type: 'tune', id: this.id, tuning });
  }

  /** 正穿着的衣服直接换成这份布形，返回还原后的样子；网格不同、不能用时为 null。期间换了衣服就不再返回 */
  restore(shape: ClothShape): Promise<DressedFrame | null> {
    this.pending = null;
    return new Promise((resolve) => {
      this.restoring.push(resolve);
      this.send({ type: 'restore', id: this.id, shape });
    });
  }

  /** 新网格就绪前收到的重铺请求，留给第一步执行。 */
  get drapeQueued(): boolean {
    return this.restarting === 'drape';
  }

  /** 重置与第一步一起发，丢掉在途旧帧。重铺时人台保持目标姿势，不闪回站立。 */
  restart(mode: ClothRestart): DressedFrame | null {
    this.pending = null;
    this.restarting = mode;
    return mode === 'standing' ? this.standing : null;
  }

  /** 每帧调用：人台的姿态、吹着的风、经过的时间 */
  step(frames: TorsoFrames, wind: WindState, dt: number): void {
    if (!this.standing) return;
    // 保留相邻姿态间的路径，尤其是绕过身体的手臂。风只取最新值。
    const route = this.pending?.route ?? [];
    route.push(poseArrays(frames));
    this.pending = { type: 'step', id: this.id, route, wind, dt: (this.pending?.dt ?? 0) + dt };
    this.flush();
  }

  /** 上一帧返回时立即续算，省去等待下一次屏幕刷新的空档。 */
  private flush(): void {
    if (!this.pending || this.inFlight || this.held) return;
    // 等待期间可能已经移动或松手，只在实际发送时采样。
    const grab = this.listener.grab(this.pending.dt);
    this.inFlight = grab || (this.restarting && this.restarting !== 'standing') ? 'immediate' : 'step';
    this.send({ ...this.pending, restart: this.restarting, grab });
    this.restarting = null;
    this.pending = null;
  }

  private receive(data: ClothResponse): void {
    if (data.type === 'lost') {
      this.listener.lost();
      return;
    }
    if (data.type === 'software') {
      this.listener.software(data.problem);
      return;
    }
    if (data.id !== this.id) return;
    if (data.type === 'unavailable') {
      this.standing = null;
      this.pending = this.inFlight = null;
      this.listener.unavailable(data.failure);
    } else if (data.type === 'dressed') {
      this.standing = data.frame;
      this.listener.dressed(data.garment, data.frame, data.restored);
    } else if (data.type === 'restored') {
      this.restoring.shift()?.(data.frame);
    } else {
      const immediate = this.inFlight === 'immediate';
      this.inFlight = null;
      if (!this.held && !this.restarting) this.listener.stepped(data.frame, immediate);
      this.flush();
    }
  }

  private send(message: ClothRequest): void {
    try {
      this.worker ??= this.open();
      this.worker.postMessage(message);
    } catch (error) {
      this.failed(String(error));
    }
  }
}
