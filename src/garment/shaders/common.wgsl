// 各着色器共用：一帧内不变的参数与基本几何。顶点的位置存成 vec4，w 为质量倒数（固定点为 0）

struct Params {
  gravity: vec3f,
  /** 子步长（秒） */
  h: f32,
  /** 每子步保留的速度比例（空气阻力） */
  drag: f32,
  /** 拉伸、受压时的柔度 ÷ h² */
  tension: f32,
  compression: f32,
  /** 弯曲：柔度的比例 ÷ h²、折痕的屈服角（弧度） */
  bendScale: f32,
  crease: f32,
  /** 布料厚度、与人台的摩擦系数、地面的高度 */
  thickness: f32,
  friction: f32,
  floor: f32,
  /** 布的内阻尼（每子步） */
  internalDamping: f32,
  /** 两层布之间保持的距离、查找接触时额外留的余量、一步最多推开多少（米） */
  distance: f32,
  slack: f32,
  recovery: f32,
  /** 已穿插处每子步退出多少（米） */
  untangle: f32,
  /** 布面上最长的一条边（米） */
  longestEdge: f32,
  /** 两次查找接触之间：相隔几个子步，各点预计最多移动多远（米） */
  searchInterval: f32,
  travel: f32,
  /** 查找各种图元用的格子边长（米） */
  vertexCell: f32,
  faceCell: f32,
  edgeCell: f32,
  vertexCount: u32,
  faceCount: u32,
  edgeCount: u32,
  collarStart: u32,
  /** 这一帧的子步数 */
  substeps: f32,
  /** 圆凳：中心的 z（x 为 0）、半径、凳面边缘的圆角，上一帧末、这一帧末凳面的高度（不高于地面就是没有） */
  stoolZ: f32,
  stoolRadius: f32,
  stoolRound: f32,
  stoolFrom: f32,
  stoolTo: f32,
  /** 门襟自由间距、压实下限、扣脚允许的最大间距 */
  placketGap: f32,
  compressedGap: f32,
  shankLength: f32,
  releaseStep: f32,
  releaseSteps: f32,
  releaseForce: f32,
  /** 坐板的三个半尺寸和圆角半径。半径为零时只用圆凳。 */
  boardX: f32,
  boardY: f32,
  boardZ: f32,
  boardRound: f32,
  /** 抓取每子步最大行程（米） */
  gripTravelLimit: f32,
  /** 腿贴地时给压在下面的布留的高度（ClothRoom.underfoot） */
  underfoot: f32,
  /** 机织面料经向相对纬向的受压柔度。 */
  warpCompression: f32,
  /** 回弹面料中线性折角在弯曲约束中的占比。 */
  sharpness: f32,
  /** 整个人台每子步一起移动的位移，见 ClothSolver 的 pace */
  driftX: f32,
  driftY: f32,
  driftZ: f32,
}

/** 一点从这次查找接触到下次查找之间预计的位移：被人台带着走的，布自己相对人台走的（可能中途停下） */
struct Move {
  led: vec3f,
  own: vec3f,
}

/** 一组约束在缓冲里的范围，或第几个子步 */
struct Range {
  start: u32,
  count: u32,
}

/** 抓取预测和实际驱动共用同一安全行程，每步至多走半个层间距。 */
fn gripTravel(p: Params) -> f32 {
  return min(0.5 * p.distance, p.travel / p.searchInterval);
}

// 每次派发的约束组按原来的颜色顺序存放，首项的 groups 给出本批长度。
struct ConstraintGroup {
  start: u32,
  count: u32,
  first: u32,
  groups: u32,
}
