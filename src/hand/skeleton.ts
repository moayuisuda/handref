/**
 * 手部骨架的唯一定义：关节命名、父子层级、手指划分，以及与 MediaPipe 21 个关键点的对应关系。
 *
 * 关节命名遵循 WebXR Hand Input 规范（模型资产也按此命名），每个关节的局部坐标系约定：
 *   -Z 沿骨骼指向指尖，+Y 指向手背（指甲一侧），X 为屈伸轴。
 * 右手模型中 +X 指向小指侧（尺侧）。
 */

export const FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky'] as const;
export type Finger = (typeof FINGERS)[number];
export type LongFinger = Exclude<Finger, 'thumb'>;
export const LONG_FINGERS: readonly LongFinger[] = ['index', 'middle', 'ring', 'pinky'];

export type HandSide = 'left' | 'right';

/** 各手指从根到尖的关节名（拇指没有中节指骨）。 */
export const FINGER_CHAINS: Readonly<Record<Finger, readonly string[]>> = {
  thumb: ['thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip'],
  ...(Object.fromEntries(
    LONG_FINGERS.map((f) => [
      f,
      ['metacarpal', 'phalanx-proximal', 'phalanx-intermediate', 'phalanx-distal', 'tip'].map(
        (part) => `${f}-finger-${part}`,
      ),
    ]),
  ) as Record<LongFinger, string[]>),
};

/** 全部 25 个关节，顺序即骨骼数组下标顺序；父关节总在子关节之前，便于正向运动学顺序遍历。 */
export const JOINTS: readonly string[] = ['wrist', ...FINGERS.flatMap((f) => FINGER_CHAINS[f])];
export const JOINT_COUNT = JOINTS.length;

export const jointIndex = (name: string): number => {
  const i = JOINTS.indexOf(name);
  if (i < 0) throw new Error(`未知关节: ${name}`);
  return i;
};

export const WRIST = 0;

/** 每个关节的父关节下标；手腕为 -1，各指掌骨挂在手腕上，其余沿手指链相连。 */
export const PARENT: readonly number[] = JOINTS.map((name) => {
  if (name === 'wrist') return -1;
  const chain = FINGERS.map((f) => FINGER_CHAINS[f]).find((c) => c.includes(name))!;
  const k = chain.indexOf(name);
  return k === 0 ? WRIST : jointIndex(chain[k - 1]);
});

/** 每个关节的子关节（末端指尖没有）；用于确定骨骼方向。 */
export const CHILD: readonly number[] = JOINTS.map((_, i) => PARENT.indexOf(i));

/**
 * MediaPipe 关键点 → 关节。
 * 0 手腕；1-4 拇指 CMC/MCP/IP/TIP；5-8 食指 MCP/PIP/DIP/TIP；以此类推。
 * 长指的 MCP 关键点对应近节指骨的起点（掌骨没有单独的关键点）。
 */
export const LANDMARK_JOINTS: readonly number[] = [
  'wrist',
  ...FINGER_CHAINS.thumb,
  ...LONG_FINGERS.flatMap((f) => FINGER_CHAINS[f].slice(1)),
].map(jointIndex);

export const LANDMARK_COUNT = 21;

/** 每个关键点沿手指的上一个关键点：各指根的上一个是手腕，手腕没有（-1） */
export const LANDMARK_PARENT: readonly number[] = Array.from({ length: LANDMARK_COUNT }, (_, i) => (i === 0 ? -1 : (i - 1) % 4 === 0 ? 0 : i - 1));

/**
 * 手掌参考点（关键点下标），用来建立手掌坐标系。
 * 只用手腕、食指根、中指根：第 2、3 掌骨与腕骨几乎刚性连接，而无名指、小指掌骨会随握拳屈曲
 * （掌弓收拢），用它们定方向会让整手朝向跟着手指弯曲而偏转。
 */
export const PALM_LANDMARKS = { wrist: 0, index: 5, middle: 9 } as const;

/**
 * 与腕骨刚性相连的关键点：手腕、拇指腕掌关节、食指根、中指根。
 * 它们之间的相对位置不随手指动作改变，用来求整手朝向的初始估计。
 */
export const RIGID_PALM_LANDMARKS: readonly number[] = [0, 1, 5, 9];

/**
 * 手部中心：手腕 → 中指 MCP 连线上的固定比例点。取在手掌上（不随手指弯曲移动），
 * 比例使伸直时指尖与腕部到中心的距离大致相等，取景更居中。模型居中、摄像头定位都以此为准。
 */
export const CENTER_JOINTS = [WRIST, LANDMARK_JOINTS[PALM_LANDMARKS.middle]] as const;
export const CENTER_RATIO = 0.75;
