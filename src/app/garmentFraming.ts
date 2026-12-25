import { Plane, Vector3 } from 'three';
import { scenePoint } from '../garment/DressedForm';
import type { GarmentSpec } from '../garment/garments';
import { limbJoints } from '../torso/bodyShape';
import { PELVIS, SIDES, type TorsoFrames } from '../torso/skeleton';

/**
 * 只包住当前半身人台的实体。上下装共用全身骨架，不能直接用所有关节定取景范围。
 * 取景只跟随姿势和版型，不随布料每一帧的褶皱抖动。
 */
export function garmentPoints({ figure, p, q }: TorsoFrames, spec: GarmentSpec): Vector3[] {
  const points: Vector3[] = [];
  const corners = (center: Vector3, radius: Vector3, visit: (point: Vector3) => void) => {
    for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) {
      visit(new Vector3(x, y, z).multiply(radius).add(center));
    }
  };
  const plane = new Plane();
  let hipWidth = 0;
  for (const { joint, shape, cut } of figure.primitives) {
    if (cut) plane.setFromNormalAndCoplanarPoint(cut.normal, cut.point);
    // 椭球的包围盒，或圆锥台两端球的包围盒。先应用人台的颈、腰、胯切面，再随骨骼转动。
    const place = (point: Vector3) => {
      if (cut && plane.distanceToPoint(point) > 0) plane.projectPoint(point, point);
      point.sub(figure.rest[joint]).applyQuaternion(q[joint]).add(p[joint]);
      if (joint === PELVIS) hipWidth = Math.max(hipWidth, Math.abs(point.x - p[joint].x));
      points.push(point);
    };
    if (shape.kind === 'ellipsoid') corners(shape.c, shape.r, place);
    else {
      corners(shape.a, new Vector3().setScalar(shape.r1), place);
      corners(shape.b, new Vector3().setScalar(shape.r2), place);
    }
  }
  if (spec.half === 'upper') {
    // 大衣下摆会低于人台，宽袖也可能超过手臂轮廓。
    const [width, depth] = spec.drape.hem;
    for (const x of [-width, width]) for (const z of [-depth, depth]) points.push(new Vector3(x, spec.hem, z));
    const { sleeve } = spec;
    if (sleeve) for (const side of SIDES) {
      const [shoulder, elbow, wrist] = limbJoints(figure, side);
      const { reach: { arm, beyond }, end } = sleeve;
      const [from, to] = arm > 1 ? [p[elbow], p[wrist]] : [p[shoulder], p[elbow]];
      const opening = from.clone().lerp(to, arm > 1 ? arm - 1 : arm).addScaledVector(to.clone().sub(from).normalize(), beyond);
      corners(opening, new Vector3().setScalar(end), (point) => points.push(point));
    }
  } else if (spec.style !== 'trousers') {
    // 坐、蹲、跪时，超过腰头到地面距离的裙长会向外铺开。用落地的一圈预留裙摆空间。
    const drop = spec.waist.top - spec.waist.width + p[PELVIS].y - figure.rest[PELVIS].y;
    if (spec.length > drop) {
      const radius = hipWidth + spec.length - drop;
      const samples = 24;
      for (let i = 0; i < samples; i++) {
        const angle = (i / samples) * 2 * Math.PI;
        points.push(new Vector3(radius * Math.cos(angle), 0, radius * Math.sin(angle)));
      }
    }
  }
  return points.map((point) => scenePoint(figure, point, point));
}
