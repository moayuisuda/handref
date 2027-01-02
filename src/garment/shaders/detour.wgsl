// 沿分界面滑动时各点位移的修正：由各接触累加（contactSolve.wgsl 的 slideAlong），motion.wgsl 的 applyDetour 取走

/** 每点四个定点数：前三个为加权和，最后一个为权重和 */
@group(0) @binding(24) var<storage, read_write> detour: array<atomic<i32>>;

const UNIT = 1048576.0;
/** 越过分界面的距离最多按这么远（米）算 */
const FARTHEST = 0.03;

/** 越过分界面 over 的点沿 back 退回，越过得多的权重大 */
fn deflect(v: u32, back: vec3f, over: f32) {
  let share = min(over, FARTHEST) / FARTHEST;
  let q = vec3i(round(back * (share * share * UNIT)));
  atomicAdd(&detour[4u * v], q.x);
  atomicAdd(&detour[4u * v + 1u], q.y);
  atomicAdd(&detour[4u * v + 2u], q.z);
  atomicAdd(&detour[4u * v + 3u], i32(round(share * UNIT)));
}

fn takeDetour(v: u32) -> vec3f {
  let sum = vec3f(vec3i(atomicExchange(&detour[4u * v], 0), atomicExchange(&detour[4u * v + 1u], 0), atomicExchange(&detour[4u * v + 2u], 0)));
  let weight = f32(atomicExchange(&detour[4u * v + 3u], 0));
  return select(vec3f(0.0), sum * (FARTHEST / max(weight, 1.0)), weight > 0.0);
}
