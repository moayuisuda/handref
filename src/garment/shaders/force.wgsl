// 各种能量对布点的作用力。并行计算时先用定点整数累加（原子加，与先后无关，结果可重复），由 motion.wgsl 的 gatherGradient 取走

@group(0) @binding(20) var<storage, read_write> force: array<atomic<i32>>;

/** 定点的单位：0.1 微牛，一个布点重约 300 微牛 */
const NEWTON = 1e7;
/** 单独一项最多这么大（牛），几十项同向相加也不溢出 */
const STRONGEST = 5.0;

fn pull(v: u32, by: vec3f) {
  let q = vec3i(round(clamp(by, vec3f(-STRONGEST), vec3f(STRONGEST)) * NEWTON));
  atomicAdd(&force[v * 3u], q.x);
  atomicAdd(&force[v * 3u + 1u], q.y);
  atomicAdd(&force[v * 3u + 2u], q.z);
}
