import { FINGER_CHAINS, JOINT_COUNT, LONG_FINGERS, jointIndex } from './skeleton';

/**
 * 手部各关节的自由度与活动范围（角度，单位：度）。
 * 摄像头关键点有噪声（尤其深度方向），若不加约束，噪声会直接表现为手指侧弯、过伸、扭转。
 * 按真实解剖限制每个关节只能在其自由度内、合理范围内活动，可以滤掉大部分不可能的姿势。
 *
 * 关节局部坐标系约定见 skeleton.ts：屈曲 = 绕局部 X 轴负向旋转；侧摆 = 绕局部 Y 轴旋转。
 */
export type JointConstraint =
  /** 与父骨骼刚性连接（食指、中指掌骨与腕骨几乎不动） */
  | { kind: 'fixed' }
  /** 单轴屈伸（指间关节、无名指/小指掌骨） */
  | { kind: 'hinge'; flex: [number, number] }
  /** 屈伸 + 侧摆两个自由度，无自转（掌指关节）：R = Ry(spread) · Rx(−flex) */
  | { kind: 'saddle'; flex: [number, number]; spread: [number, number] }
  /**
   * 拇指腕掌关节（鞍状）：外展 lift、内收 across 两个主自由度，掌骨随之联动旋前（对掌，见 joints.ts 的 thumbBaseRotation）；
   * twist 为联动之外的少量额外自转
   */
  | { kind: 'opposition'; lift: [number, number]; across: [number, number]; twist: [number, number] }
  /** 整手根节点（手腕），不受父骨骼约束 */
  | { kind: 'root' };

const hinge = (min: number, max: number): JointConstraint => ({ kind: 'hinge', flex: [min, max] });

function buildConstraints(): JointConstraint[] {
  const constraints: (JointConstraint | undefined)[] = Array.from({ length: JOINT_COUNT });
  const set = (name: string, c: JointConstraint) => (constraints[jointIndex(name)] = c);

  set('wrist', { kind: 'root' });
  const [thumbBase, thumbMcp, thumbIp, thumbTip] = FINGER_CHAINS.thumb;
  set(thumbBase, { kind: 'opposition', lift: [-30, 70], across: [-40, 70], twist: [-30, 30] });
  // 上限取真实手势的 99.9% 分位（InterHand2.6M，掌指关节折角 103°）：拇指弯折、横贴在掌前时要弯到 90° 以上，
  // 上限取小了只能改成抬到掌前才对得上画面
  set(thumbMcp, hinge(-25, 105));
  set(thumbIp, hinge(-35, 90));

  // 掌弓：无名指、小指掌骨可随握拳略微屈曲
  const metacarpalFlex = { index: 0, middle: 0, ring: 15, pinky: 25 };
  for (const f of LONG_FINGERS) {
    const [meta, prox, inter, distal, tip] = FINGER_CHAINS[f];
    set(meta, metacarpalFlex[f] > 0 ? hinge(-3, metacarpalFlex[f]) : { kind: 'fixed' });
    set(prox, { kind: 'saddle', flex: [-35, 100], spread: [-30, 30] });
    set(inter, hinge(-8, 115));
    set(distal, hinge(-20, 90));
    set(tip, { kind: 'fixed' });
  }
  set(thumbTip, { kind: 'fixed' });
  return constraints.map((c, i) => {
    if (!c) throw new Error(`关节 ${i} 缺少约束`);
    return c;
  });
}

/** 按关节下标索引的约束表 */
export const JOINT_CONSTRAINTS: readonly JointConstraint[] = buildConstraints();
