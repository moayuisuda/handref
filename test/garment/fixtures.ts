import { OUTFIT_KINDS, SHIRT_FITS, garmentSpec, type GarmentKind, type GarmentSpec, type TopKind, type TopSpec, type TrousersSpec } from '../../src/garment/garments';
import { buildGarment, patternFrames, type GarmentMesh } from '../../src/garment/pattern';
import { draftTrousers } from '../../src/garment/draftTrousers';
import { sew } from '../../src/garment/panelMesh';
import { BodyShape } from '../../src/torso/bodyShape';
import { GARMENT_POSES } from '../../src/garment/poses';
import { bindForm, buildDressForm } from '../../src/torso/dressForm';
import { FIGURES, UPPER_FIGURES, type Figure } from '../../src/torso/figures';
import { createTorsoPose, torsoPoseFromAngles } from '../../src/torso/joints';
import type { Support } from '../../src/torso/stool';
import { createFrames, torsoForwardKinematics, type TorsoFrames } from '../../src/torso/skeleton';
import { loadTestForm } from '../assets';

/** 不特别说明时用的人台 */
export const BODY = FIGURES.upper.female;

/** 套装能摆的全部姿势 */
export const OUTFIT_POSES = [...new Set(OUTFIT_KINDS.flatMap((kind) => GARMENT_POSES[kind]))];
export const shirts = UPPER_FIGURES.flatMap((figure) => SHIRT_FITS.map((fit) => [figure, fit] as const));

export const framesOf = (angles: ArrayLike<number>, figure = BODY, seat: Support = true): TorsoFrames =>
  torsoForwardKinematics(torsoPoseFromAngles(angles, createTorsoPose()), createFrames(figure), seat);

/** 人台显示网格的静止形状与蒙皮 */
export async function formSkin(figure: Figure) {
  const form = figure.mesh ? await loadTestForm(figure.mesh) : buildDressForm(figure);
  return { points: form.getAttribute('position'), skin: bindForm(form, figure) };
}

/** 各件衣服（衬衫为标准版型） */
export const specOf = (kind: GarmentKind) => garmentSpec(kind, 'regular', 'female');
export const topSpec = (kind: TopKind): TopSpec => garmentSpec(kind, 'regular', 'female');

/** 保留纸样上的缝线名称，便于在模拟后的布面追踪同一组顶点。 */
export function sewnTrousers(spec: TrousersSpec) {
  const frames = patternFrames(FIGURES.lower);
  return sew(draftTrousers(spec, new BodyShape(frames.figure).setPose(frames), frames), spec.cell);
}

const meshes = new Map<GarmentSpec, GarmentMesh>();

export const meshOf = (kind: GarmentKind): GarmentMesh => {
  const spec = specOf(kind);
  if (!meshes.has(spec)) meshes.set(spec, buildGarment(spec));
  return meshes.get(spec)!;
};
