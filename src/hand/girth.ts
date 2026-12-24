import { Vector3 } from 'three';
import type { HandAsset } from './HandAsset';
import { CHILD, JOINT_COUNT } from './skeleton';

/**
 * 一节骨段的粗细（米）：横截面半宽（靠近起点、靠近终点），手背到掌面的半厚，以及网格沿骨骼方向的最远处（指尖用）。
 * 手指的宽与厚相近；掌骨不同：手掌的宽度由相邻几根掌骨分摊，每根的半宽只有约 1cm，而手掌半厚约 1.6~1.8cm。
 */
export interface Girth {
  start: number;
  end: number;
  thickness: number;
  reach: number;
}

/**
 * 从真人手模量出每节骨段的粗细（球关节手的零件尺寸、拟合时拇指不穿插约束共用）：取主要由该骨骼驱动的顶点，换到骨骼坐标系，
 * 在骨段中部与远端两段内取横向分布的 5%–95% 区间的一半为半宽，中部到远端取手背—掌面方向的同样区间为半厚（起点附近混着指蹼，不用）。
 */
export function measureGirth({ geometry, rig }: HandAsset): Girth[] {
  const position = geometry.getAttribute('position');
  const skinIndex = geometry.getAttribute('skinIndex');
  const local = Array.from({ length: JOINT_COUNT }, () => [] as Vector3[]);
  for (let v = 0; v < position.count; v++) {
    const j = skinIndex.getComponent(v, 0); // 权重已按大小排序，首个即主导骨骼
    local[j].push(new Vector3().fromBufferAttribute(position, v).applyMatrix4(rig.boneInverses[j]));
  }
  return local.map((points, j) => {
    if (CHILD[j] < 0) return { start: 0, end: 0, thickness: 0, reach: 0 };
    const length = rig.localOffsets[CHILD[j]].length();
    // 骨骼坐标系：X 为屈伸轴（横向），Y 指向手背
    const halfSpread = (axis: 'x' | 'y', from: number, to: number) => {
      const values = points.filter((p) => -p.z >= from * length && -p.z <= to * length).map((p) => p[axis]);
      return (quantile(values, 0.95) - quantile(values, 0.05)) / 2;
    };
    return {
      start: halfSpread('x', 0.4, 0.6),
      end: halfSpread('x', 0.7, 0.9),
      thickness: halfSpread('y', 0.4, 0.9),
      reach: quantile(points.map((p) => -p.z), 0.995),
    };
  });
}

function quantile(values: number[], q: number): number {
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[Math.floor(q * (sorted.length - 1))];
}
