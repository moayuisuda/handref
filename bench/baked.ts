import { mkdirSync, writeFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { BAKED_FILES, defaultFrames } from '../src/garment/baked';
import type { DressOptions } from '../src/garment/clothProtocol';
import { ClothSimulation } from '../src/garment/ClothSimulation';
import { defaultWind, garmentSpec, remeshed, sizedGarment, tunedFabric } from '../src/garment/garments';
import { buildGarment } from '../src/garment/pattern';
import { defaultPose } from '../src/garment/poses';
import { approachPose, createTorsoPose, torsoPoseFromAngles } from '../src/torso/joints';
import { torsoAnglesById } from '../src/torso/presets';
import { createFrames, torsoForwardKinematics } from '../src/torso/skeleton';
import { gpu } from '../test/gpu';

const GRAVITY = new Vector3(0, -9.8, 0);
const FRAME = 1 / 60;
/** 换姿势的平滑速率，与 GarmentController 切预设时相同 */
const RATE = 7;
/** 有风的衣服不会静止，吹这么多秒后取当时的样子 */
const BLOWN = 10;

/** 与网页（cloth.worker.ts）一样裁好一件衣服 */
export function dressed({ kind, fit, upperFigure, pleatedLength, sleeve, detail, tuning, unbuttoned }: DressOptions): ClothSimulation {
  const spec = garmentSpec(kind, fit, upperFigure);
  return new ClothSimulation(gpu, buildGarment(remeshed(sizedGarment(spec, pleatedLength, sleeve), detail)), tunedFabric(spec, tuning), unbuttoned);
}

/** 从裁片穿到站好 */
export async function simulateStanding(options: DressOptions): Promise<{ cloth: ClothSimulation; standing: Float32Array }> {
  const cloth = dressed(options);
  await cloth.prepareStanding(GRAVITY);
  return { cloth, standing: cloth.standing.positions };
}

/** 从站好摆成默认姿势，直到停稳 */
async function simulatePosed(cloth: ClothSimulation, { kind }: DressOptions): Promise<Float32Array> {
  const { figure, stand } = cloth.mesh;
  const wind = defaultWind(kind);
  const target = torsoPoseFromAngles(torsoAnglesById(defaultPose(kind)), createTorsoPose());
  const led = torsoPoseFromAngles(stand, createTorsoPose()), current = torsoPoseFromAngles(stand, createTorsoPose());
  const goal = defaultFrames(kind, figure);
  for (let time = 0; !wind.speed || time < BLOWN; time += FRAME) {
    approachPose(led, current, target, 1 - Math.exp(-RATE * FRAME));
    cloth.head(torsoForwardKinematics(current, createFrames(figure), goal.stool > 0));
    if (!await cloth.step(GRAVITY, FRAME, wind)) break;
  }
  return cloth.positions.slice();
}

/** 写出 src/garment/baked/ 下的文件。参数为文件名的开头，只重算这些 */
export async function bakeGarments(only = ''): Promise<void> {
  mkdirSync(new URL('../src/garment/baked/', import.meta.url), { recursive: true });
  for (const { name, options, url } of BAKED_FILES) {
    if (!name.startsWith(only)) continue;
    const start = performance.now();
    const { cloth, standing } = await simulateStanding(options);
    const posed = await simulatePosed(cloth, options);
    cloth.dispose();
    writeFileSync(url, Buffer.concat([standing, posed].map(({ buffer }) => new Uint8Array(buffer as ArrayBuffer))));
    console.log(`${name} ${((performance.now() - start) / 1000).toFixed(1)}s`);
  }
}
