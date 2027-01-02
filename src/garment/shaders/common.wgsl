// 各着色器共用：一帧内不变的参数与基本几何。顶点的位置存成 vec4，w 为质量倒数（固定点为 0）

struct Params {
  gravity: vec3f,
  /** 子步长（秒） */
  h: f32,
  /** 每子步保留的速度比例（空气阻力） */
  drag: f32,
  /** 弯曲：抗弯刚度的比例、折痕的屈服角（弧度） */
  bendScale: f32,
  crease: f32,
  /** 布料厚度、与人台的摩擦系数、地面的高度 */
  thickness: f32,
  friction: f32,
  floor: f32,
  /** 布的内阻尼（ClothSolver 的 INTERNAL_DAMPING） */
  internalDamping: f32,
  /** 纱线之间的干摩擦让布减速多少（米/秒²，ClothSolver 的 YARN_FRICTION） */
  yarnFriction: f32,
  /** 两层布之间保持的距离、查找接触时额外留的余量（米） */
  distance: f32,
  slack: f32,
  /** 两层布压在一起、扣子拉紧时的刚度（牛 / 米） */
  contact: f32,
  button: f32,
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
  /** 门襟自由间距、扣脚允许的最大间距 */
  placketGap: f32,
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
  /** 回弹面料（garments.ts 的 bending）为 1，留折痕的为 0 */
  elastic: f32,
  /** 回弹面料里线性折角在弯曲约束中的占比 */
  sharpness: f32,
}

/** 一点从这次查找接触到下次查找之间预计的位移：被人台带着走的，布自己相对人台走的（可能中途停下） */
struct Move {
  led: vec3f,
  own: vec3f,
}

/** 缓冲里连续的一段 */
struct Range {
  start: u32,
  count: u32,
}

/** 人台对一个布点的牵引 */
struct Tether {
  /** 锚点这一帧末的位置；w 为沿锚点法线向内最多移动的距离 */
  anchor: vec4f,
  /** 锚点处衣服的外法线：后挡的方向；w 为离锚点的最大距离，负数不限 */
  normal: vec4f,
  /** 袖头滑动的方向，只能从锚点往这个方向去；其余各点为 0 */
  slide: vec4f,
  /** 人台每子步带着这一点走的位移（一帧内匀速） */
  carried: vec4f,
}

/** 人台在一个布点附近的表面 */
struct Nearby {
  /** 切平面：外法线与偏移，离人台的距离 = normal·x + w + (1 − t)·normal·sweep，t 为子步在一帧中的位置 */
  plane: vec4f,
  /** 那里的表面在一帧内的位移，w 为会不会碰到 */
  sweep: vec4f,
}
