import { Plane, Vector3, type PerspectiveCamera } from 'three';
import { pointerRay } from './pointerRay';
import type { ClothGrab } from '../garment/clothProtocol';
import { GRIP_SPEED, stepDuration } from '../garment/clothTime';
import type { DressedForm } from '../garment/DressedForm';

/** 只保留指针的最新目标。按实际派发的模拟时间消费行程，避免快拖松手时丢掉未算的部分。 */
export class GripMotion {
  private readonly reached = new Vector3();
  private readonly goal = new Vector3();
  private released = false;

  constructor(private readonly grab: ClothGrab) {}

  move(delta: Vector3): void {
    this.goal.copy(delta);
  }

  finish(radius: number): void {
    this.released = true;
    // 指针可能移到画布外。仅补走衣物自身尺度内的行程，遇到阻挡也不等待布面追上。
    this.goal.sub(this.reached).clampLength(0, radius).add(this.reached);
  }

  sample(dt: number): ClothGrab | null {
    const gap = this.goal.distanceTo(this.reached);
    if (this.released && !gap) return null;
    const travel = GRIP_SPEED * stepDuration(dt);
    if (gap <= travel) this.reached.copy(this.goal);
    else this.reached.lerp(this.goal, travel / gap);
    this.reached.toArray(this.grab.offset);
    return this.grab;
  }
}

/** 只在按下时拾取。拖动过程中始终抓着同一块布，指针越过身体轮廓也不换层。 */
export class ClothDrag {
  private readonly plane = new Plane();
  private readonly start = new Vector3();
  private pointer: number | null = null;
  private serial = 0;
  private motion: GripMotion | null = null;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly camera: PerspectiveCamera,
    private readonly model: DressedForm,
  ) {
    // 在 OrbitControls 之前截获命中布面的主键，空白处和其他按键仍交给镜头。
    canvas.addEventListener('pointermove', (e) => this.move(e));
    canvas.addEventListener('pointerup', (e) => {
      if (e.pointerId !== this.pointer) return;
      this.move(e);
      this.motion!.finish(this.model.cloth.boundingSphere!.radius);
      this.detach();
    });
    for (const name of ['pointercancel', 'lostpointercapture'] as const) {
      canvas.addEventListener(name, (e) => {
        if (this.pointer === e.pointerId) this.release();
      });
    }
    window.addEventListener('blur', () => this.release());
  }

  set enabled(on: boolean) {
    this.canvas.classList.toggle('pullable', on);
    if (on) this.canvas.addEventListener('pointerdown', this.begin, true);
    else {
      this.canvas.removeEventListener('pointerdown', this.begin, true);
      this.release();
    }
  }

  sample(dt: number): ClothGrab | null {
    if (!this.motion) return null;
    const grab = this.motion.sample(dt);
    if (!grab) this.motion = null;
    return grab;
  }

  /** 取消、切换姿势或换衣时，旧网格上的拖动全部失效。 */
  release(): void {
    this.motion = null;
    this.detach();
  }

  private detach(): void {
    const id = this.pointer;
    if (id === null) return;
    this.pointer = null;
    this.canvas.classList.remove('pulling');
    if (this.canvas.hasPointerCapture(id)) this.canvas.releasePointerCapture(id);
  }

  private readonly begin = (e: PointerEvent): void => {
    if (!this.model.root.visible) return;
    if (this.pointer !== null) {
      e.stopImmediatePropagation();
      return;
    }
    if (!e.isPrimary || e.button !== 0) return;
    this.motion = null;
    const hit = this.model.pickCloth(pointerRay(this.canvas, this.camera, e));
    if (!hit?.face || !hit.barycoord) return;
    e.stopImmediatePropagation();
    e.preventDefault();
    this.pointer = e.pointerId;
    this.canvas.setPointerCapture(e.pointerId);
    this.canvas.classList.add('pulling');
    this.plane.setFromNormalAndCoplanarPoint(this.camera.getWorldDirection(new Vector3()), hit.point);
    this.model.root.worldToLocal(this.start.copy(hit.point));
    const { a, b, c } = hit.face;
    this.motion = new GripMotion({ id: ++this.serial, vertices: [a, b, c], weights: hit.barycoord.toArray(), offset: [0, 0, 0] });
  };

  private move(e: PointerEvent): void {
    if (!this.motion || e.pointerId !== this.pointer) return;
    const point = pointerRay(this.canvas, this.camera, e).ray.intersectPlane(this.plane, new Vector3());
    if (!point) return;
    this.motion.move(this.model.root.worldToLocal(point).sub(this.start));
  }
}
