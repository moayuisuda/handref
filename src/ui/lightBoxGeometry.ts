import { Box3, Matrix3, PerspectiveCamera, Ray, Raycaster, Vector2, Vector3 } from 'three';

/** 房间（半边长，坐标为右、上、朝镜头）：手在中心，灯贴在墙面、天花板或地面上，从所在位置照向手 */
export const ROOM = new Vector3(1, 0.75, 1);

/**
 * 盒子的正面就是屏幕（主光方向相对镜头）：从正前方高处往下看进房间，前墙是外框，后墙是中间的小框，
 * 俯视让地面露出来，灯在地面、天花板时远近看得出。视场角与距离只决定透视，盒子在画面中的大小与位置由 fitBox 定
 */
const FOV = 50;
const PITCH = 22 * (Math.PI / 180);
const VIEW_DISTANCE = 3.4;

/** 从房间中心沿 direction 射出，落在哪面墙（轴 0/1/2 = 左右墙/天花板地面/前后墙，及正负侧）的哪一点 */
export function wallPoint(direction: Vector3, out: Vector3): { axis: number; sign: number } {
  let axis = 0;
  let t = Infinity;
  for (let i = 0; i < 3; i++) {
    const ti = ROOM.getComponent(i) / Math.abs(direction.getComponent(i));
    if (ti < t) [axis, t] = [i, ti];
  }
  out.copy(direction).multiplyScalar(t);
  return { axis, sign: Math.sign(direction.getComponent(axis)) };
}

const ROOM_BOX = new Box3(ROOM.clone().negate(), ROOM.clone());

/** 盒子的视角相机（俯视、正对屏幕） */
export function boxCamera(aspect: number): PerspectiveCamera {
  const camera = new PerspectiveCamera(FOV, aspect, 0.1, 20);
  camera.position.set(0, Math.sin(PITCH), Math.cos(PITCH)).multiplyScalar(VIEW_DISTANCE);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  fitBox(camera, aspect);
  return camera;
}

/** 盒子外框占画面的比例（其余为四周留边） */
const FILL = 0.92;

/**
 * 按画布宽高比取景：量出盒子八个角投影到画面上的范围，用 view offset 把这个范围放大、居中到画面里，
 * 上下左右留边一样，较紧的一边占 FILL。只裁取投影平面，不改视点，透视不变
 */
export function fitBox(camera: PerspectiveCamera, aspect: number): void {
  camera.aspect = aspect;
  camera.clearViewOffset();
  const min = new Vector2(Infinity, Infinity);
  const max = new Vector2(-Infinity, -Infinity);
  for (let i = 0; i < 8; i++) {
    const corner = scratch.set(i & 1 ? ROOM.x : -ROOM.x, i & 2 ? ROOM.y : -ROOM.y, i & 4 ? ROOM.z : -ROOM.z).project(camera);
    min.set(Math.min(min.x, corner.x), Math.min(min.y, corner.y));
    max.set(Math.max(max.x, corner.x), Math.max(max.y, corner.y));
  }
  // 投影坐标（-1~1）里的中心与缩放倍数 → 整幅画面（宽 aspect、高 1，setViewOffset 按此定宽高比）中裁取的子区域
  const scale = (2 * FILL) / Math.max(max.x - min.x, max.y - min.y);
  const cx = (((min.x + max.x) / 2 + 1) / 2) * aspect;
  const cy = (1 - (min.y + max.y) / 2) / 2;
  camera.setViewOffset(aspect, 1, cx - aspect / scale / 2, cy - 1 / scale / 2, aspect / scale, 1 / scale);
}

/**
 * 从视点看，盒子表面分两层：近层是朝向视点的面（前墙、天花板，从外面看到），远层是其余的面（从里面看到）。
 * 画面上盒子轮廓内的每一点，在两层上各对应一个位置；两层在轮廓线上相接
 */
type Layer = 'near' | 'far';

/** 墙面上的点属于哪一层：所在的面朝向视点即为近层 */
export function layerOf(point: Vector3, eye: Vector3): Layer {
  const wall = wallPoint(point, scratch);
  return wall.sign * eye.getComponent(wall.axis) > ROOM.getComponent(wall.axis) ? 'near' : 'far';
}

/** 视线落在指定层上的点；视线没穿过盒子返回 null */
function pointOnLayer(ray: Ray, layer: Layer, out: Vector3): Vector3 | null {
  if (!ray.intersectBox(ROOM_BOX, out)) return null;
  if (layer === 'near') return out;
  // 从视线远处反向射回，进入盒子的点即原视线穿出盒子的点（远层）
  reverse.origin.copy(ray.direction).multiplyScalar(4 * ROOM.length()).add(ray.origin);
  reverse.direction.copy(ray.direction).negate();
  return reverse.intersectBox(ROOM_BOX, out);
}

const reverse = new Ray();
const scratch = new Vector3();

/** 正面俯视时前墙和顶面组成六边形外轮廓。用等比例的屏幕坐标计算，避免宽高比扭曲折返方向。 */
function outline(camera: PerspectiveCamera) {
  const corners = [
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [1, 1, -1], [-1, 1, -1], [-1, 1, 1],
  ].map(([x, y, z]) => {
    const p = new Vector3(x, y, z).multiply(ROOM).project(camera);
    return new Vector2(p.x * camera.aspect, p.y);
  });
  return corners.map((a, i) => {
    const b = corners[(i + 1) % corners.length];
    const normal = new Vector2(b.y - a.y, a.x - b.x).normalize();
    const { x, y } = normal;
    const offset = normal.dot(a);
    // 对直线 n·p = offset 作镜像，沿棱的分量不变，越过棱的分量折回投影内。
    const mirror = new Matrix3().set(
      1 - 2 * x * x, -2 * x * y, 2 * x * offset,
      -2 * x * y, 1 - 2 * y * y, 2 * y * offset,
      0, 0, 1,
    );
    return { normal, offset, mirror };
  });
}

/** 一次连续拖动。两层在外轮廓处相接，把相邻层沿跨过的棱展开到指针所在的一侧。 */
export class LightBoxDrag {
  private readonly edges;
  private readonly transform: Matrix3;
  private readonly raycaster = new Raycaster();
  private readonly start = new Vector2();
  private readonly end = new Vector2();
  private started = false;

  constructor(private readonly camera: PerspectiveCamera, private layer: Layer) {
    this.edges = outline(camera);
    this.transform = new Matrix3().makeScale(camera.aspect, 1);
  }

  /** 输入画布归一化坐标，输出灯在房间上的位置。按在留白处时等指针进入盒子。 */
  move(pointer: Vector2, out: Vector3): Vector3 | null {
    const end = this.end.copy(pointer).applyMatrix3(this.transform);
    // 快速拖动可能一次跨过多条边，按路径顺序逐次折叠，结果与事件采样频率无关。
    for (;;) {
      let first = 1;
      let crossing: Matrix3 | undefined;
      let corner = false;
      for (const { normal, offset, mirror } of this.edges) {
        const beyond = normal.dot(end) - offset;
        if (beyond <= 1e-12) continue;
        if (!this.started) return null;
        const inside = Math.max(0, offset - normal.dot(this.start));
        const t = inside / (inside + beyond);
        if (crossing && Math.abs(t - first) < 1e-10) {
          corner = true;
        } else if (t < first) {
          first = t;
          crossing = mirror;
          corner = false;
        }
      }
      if (!crossing) break;
      this.start.lerp(end, first);
      // 正好穿过顶点时，两条棱同时相交。绕顶点折回一次，避免选棱顺序导致来回路径不一致。
      if (corner) {
        crossing = new Matrix3().set(-1, 0, 2 * this.start.x, 0, -1, 2 * this.start.y, 0, 0, 1);
      }
      this.transform.premultiply(crossing);
      end.applyMatrix3(crossing);
      this.layer = this.layer === 'near' ? 'far' : 'near';
    }
    this.started = true;
    this.start.copy(end);
    // 只在发射射线时向内留出浮点误差，精确按在棱上也能命中，且不改变拖动轨迹。
    end.multiplyScalar(1 - 1e-10);
    end.x /= this.camera.aspect;
    this.raycaster.setFromCamera(end, this.camera);
    return pointOnLayer(this.raycaster.ray, this.layer, out);
  }
}
