import { MathUtils, Matrix4, PerspectiveCamera, Quaternion, Vector3 } from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TrackballControls } from 'three/addons/controls/TrackballControls.js';

/** 取景时主体半径之外留出的余量 */
const MARGIN = 1.15;
const TRANSITION_SECONDS = 0.7;

export interface Framing {
  /** 手动拖动、缩放或平移后的构图不随窗口变化重新取景。 */
  manual?: true;
  position: [number, number, number];
  target: [number, number, number];
  up: [number, number, number];
}

interface Transition {
  elapsed: number;
  fromRotation: Quaternion;
  toRotation: Quaternion;
  toDir: Vector3;
  toUp: Vector3;
  fromTarget: Vector3;
  toTarget: Vector3;
  fromDistance: number;
  toDistance: number;
}

/**
 * 镜头围绕目标点观察。手部可自由翻转，人台始终以世界竖轴为上方向。
 *
 * 「透视强度」= 视场角。改变视场角时同步改变距离（希区柯克变焦），主体大小不变、只改变透视畸变，
 * 便于对比长焦（接近平行投影）与广角（夸张的近大远小）。
 */
export class CameraRig {
  readonly camera = new PerspectiveCamera(35, 1, 0.01, 20);
  readonly target = new Vector3();
  /** 切换视角时暂停交互，到达后按当前主体重新接管。 */
  private controls: OrbitControls | TrackballControls | null = null;
  private readonly listeners: (() => void)[] = [];

  private userMoved = false;
  private transition: Transition | null = null;

  get manual(): boolean {
    return this.userMoved;
  }

  constructor(private readonly dom: HTMLElement, private readonly mode: () => 'orbit' | 'trackball') {
    this.camera.position.set(0.25, 0.12, 0.45);
    this.camera.lookAt(this.target);
  }

  /** 视角改变时调用 listener（切换视角时在到达之后） */
  onChange(listener: () => void): void {
    this.listeners.push(listener);
  }

  private releaseControl(): void {
    if (!this.controls) return;
    this.controls.dispose();
    // OrbitControls 断开时写入内联 cursor: auto，会覆盖布料工具的抓取光标。
    if (this.controls instanceof OrbitControls) this.dom.style.cursor = '';
    this.controls = null;
  }

  private takeControl(): void {
    this.releaseControl();
    // 构造时直接传画布会先触发一次 disconnect，再连接。显式连接只绑定一次。
    const controls = this.mode() === 'trackball' ? new TrackballControls(this.camera) : new OrbitControls(this.camera);
    controls.connect(this.dom);
    controls.target = this.target;
    controls.minDistance = 0.05;
    controls.maxDistance = 5;
    if (controls instanceof TrackballControls) {
      // 斜视时预设的上方向未必垂直于视线。用实际屏幕上方向，让平移始终沿屏幕。
      this.camera.up.projectOnPlane(this.camera.position.clone().sub(this.target)).normalize();
      controls.handleResize();
      controls.staticMoving = true;
      this.sizeTrackball(controls);
    }
    controls.update();
    controls.addEventListener('change', () => {
      this.userMoved = true;
      this.notify();
    });
    this.controls = controls;
    this.notify();
  }

  private notify(): void {
    for (const listener of this.listeners) listener();
  }

  /** 预设切换尚未播完就离开页面时，记住目标视角。 */
  get framing(): Framing {
    const t = this.transition;
    const position = t ? t.toTarget.clone().addScaledVector(t.toDir, t.toDistance) : this.camera.position;
    return {
      manual: this.manual || undefined,
      position: position.toArray(),
      target: (t?.toTarget ?? this.target).toArray(),
      up: (t?.toUp ?? this.camera.up).toArray(),
    };
  }

  restore({ position, target, up, manual }: Framing): void {
    this.userMoved = !!manual;
    this.transition = null;
    this.camera.position.fromArray(position);
    this.target.fromArray(target);
    this.camera.up.fromArray(up);
    this.takeControl();
  }

  resize(width: number, height: number): void {
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    if (this.controls instanceof TrackballControls) {
      this.controls.handleResize();
      this.sizeTrackball(this.controls);
    }
  }

  private sizeTrackball(controls: TrackballControls): void {
    // Trackball 按画布半宽计算弧度，换算成与人台相同的拖动一屏高度转一圈。
    controls.rotateSpeed = Math.PI * this.camera.aspect;
  }

  /** 改变视场角并保持主体在画面中的大小 */
  setFov(fov: number): void {
    const p = this.camera;
    if (fov === p.fov) return;
    const scale = Math.tan(MathUtils.degToRad(p.fov) / 2) / Math.tan(MathUtils.degToRad(fov) / 2);
    p.fov = fov;
    p.updateProjectionMatrix();
    p.position.sub(this.target).multiplyScalar(scale).add(this.target);
  }

  /** 手按半径取景，衣服按当前视角下的可见形体取景。 */
  look(direction: Vector3, up: Vector3, subject: number | Vector3[], bottom = 0): void {
    const { center, distance } = typeof subject === 'number'
      ? { center: new Vector3(), distance: this.fitDistance(subject) }
      : fitPoints(this.camera, direction, up, subject, bottom);
    this.userMoved = false;
    this.releaseControl();
    const cam = this.camera;
    const offset = cam.position.clone().sub(this.target);
    this.transition = {
      elapsed: 0,
      fromRotation: cam.quaternion.clone(),
      toRotation: viewRotation(direction, up),
      toDir: direction.clone().normalize(),
      toUp: up.clone().normalize(),
      fromTarget: this.target.clone(),
      toTarget: center.clone(),
      fromDistance: offset.length(),
      toDistance: distance,
    };
  }

  /** 画面中的姿势还在变化，跟随它平移和推拉，沿用当前的转场进度与视角。 */
  follow(points: Vector3[], bottom: number): void {
    const t = this.transition;
    const direction = t?.toDir ?? this.camera.position.clone().sub(this.target).normalize();
    const { center, distance } = fitPoints(this.camera, direction, t?.toUp ?? this.camera.up, points, bottom);
    if (t) {
      t.toTarget.copy(center);
      t.toDistance = distance;
    } else {
      this.target.copy(center);
      this.camera.position.copy(center).addScaledVector(direction, distance);
    }
  }

  update(dt: number): void {
    if (this.transition) this.stepTransition(dt);
    else if (this.controls instanceof TrackballControls) this.controls.update();
  }

  private stepTransition(dt: number): void {
    const t = this.transition!;
    t.elapsed += dt;
    const k = MathUtils.smootherstep(Math.min(t.elapsed / TRANSITION_SECONDS, 1), 0, 1);
    const cam = this.camera;

    // 倒置后回到预设时，单独插值视线和上方向可能使两者平行，导致画面瞬间翻面。
    cam.quaternion.slerpQuaternions(t.fromRotation, t.toRotation, k);
    this.target.lerpVectors(t.fromTarget, t.toTarget, k);
    cam.position.set(0, 0, MathUtils.lerp(t.fromDistance, t.toDistance, k)).applyQuaternion(cam.quaternion).add(this.target);
    if (k < 1) return;
    cam.up.copy(t.toUp);
    this.transition = null;
    this.takeControl();
  }

  private fitDistance(radius: number): number {
    return (radius * MARGIN) / Math.sin(MathUtils.degToRad(this.camera.fov) / 2);
  }
}

function viewRotation(direction: Vector3, up: Vector3): Quaternion {
  return new Quaternion().setFromRotationMatrix(new Matrix4().lookAt(direction, new Vector3(), up));
}

/** 根据透视投影求同时容纳所有点的最近镜头。bottom 是底部工具栏占画布高度的比例。 */
export function fitPoints(camera: PerspectiveCamera, direction: Vector3, up: Vector3, points: Vector3[], bottom: number) {
  const rotation = viewRotation(direction, up);
  const inverse = rotation.clone().invert();
  const tan = Math.tan(MathUtils.degToRad(camera.fov / 2));
  const fill = 0.86; // 可用画面四周各留 7%，容纳布料松量。
  const horizontal = tan * camera.aspect * fill;
  const vertical = tan * (1 - bottom) * fill;
  const offset = tan * bottom;
  const min = new Vector3().setScalar(Infinity);
  const max = new Vector3().setScalar(-Infinity);
  const local = new Vector3();
  for (const point of points) {
    const { x, y, z } = local.copy(point).applyQuaternion(inverse);
    // 近处的点投影更大。把四条视锥边界按各点的深度折算到同一平面。
    min.min(local.set(x - z * horizontal, y - z * (vertical - offset), z));
    max.max(local.set(x + z * horizontal, y + z * (vertical + offset), z));
  }
  const size = new Vector3().subVectors(max, min);
  const eye = Math.max(size.x / (2 * horizontal), size.y / (2 * vertical));
  const center = new Vector3().lerpVectors(min, max, 0.5);
  center.y -= eye * offset;
  return { distance: eye - center.z, center: center.applyQuaternion(rotation) };
}
