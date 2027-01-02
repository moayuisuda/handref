import { mkdirSync, writeFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { BAKED_DRESSES, bakedFile, presetFrames } from '../src/garment/baked';
import type { DressOptions } from '../src/garment/clothProtocol';
import { ClothSimulation } from '../src/garment/ClothSimulation';
import { defaultWind, garmentSpec, remeshed, sizedGarment, tunedFabric } from '../src/garment/garments';
import { buildGarment } from '../src/garment/pattern';
import { approachPose, createTorsoPose, torsoPoseFromAngles } from '../src/torso/joints';
import { torsoAnglesById, type PresetId } from '../src/torso/presets';
import { createFrames, torsoForwardKinematics } from '../src/torso/skeleton';
import { gpu } from '../test/gpu';

const GRAVITY = new Vector3(0, -9.8, 0);
const FRAME = 1 / 60;
/** 换姿势的平滑速率，与 GarmentController 切预设时相同 */
const RATE = 7;
/** 有风的衣服不会静止，吹这么多秒后取当时的样子 */
const BLOWN = 10;
/** 网页上停下两三秒就不再算，堆着的布角那时还没塌完。预先算不赶时间，停下后用感觉不到的微风唤醒这么多次，让它塌稳 */
const NUDGES = 2;

/** 与网页（cloth.worker.ts）一样裁好一件衣服 */
export function dressed({ kind, fit, upperFigure, pleatedLength, sleeve, detail, tuning, unbuttoned }: DressOptions): ClothSimulation {
  const spec = garmentSpec(kind, fit, upperFigure);
  return new ClothSimulation(gpu, buildGarment(remeshed(sizedGarment(spec, pleatedLength, sleeve), detail)), tunedFabric(spec, tuning), unbuttoned);
}

/** 从裁片穿到站好 */
export async function simulateStanding(options: DressOptions): Promise<{ cloth: ClothSimulation; standing: Float32Array; restart: () => void }> {
  const cloth = dressed(options);
  const restart = await cloth.prepareStanding(GRAVITY);
  return { cloth, standing: cloth.standing.positions, restart };
}

/** 从站好摆成这个姿势，直到停稳 */
async function simulatePosed(cloth: ClothSimulation, { kind }: DressOptions, preset: PresetId): Promise<Float32Array> {
  const { figure, stand } = cloth.mesh;
  const wind = defaultWind(kind);
  const target = torsoPoseFromAngles(torsoAnglesById(preset), createTorsoPose());
  const led = torsoPoseFromAngles(stand, createTorsoPose()), current = torsoPoseFromAngles(stand, createTorsoPose());
  const goal = presetFrames(preset, figure);
  let nudges = wind.speed ? 0 : NUDGES, breeze = wind;
  for (let time = 0; !wind.speed || time < BLOWN; time += FRAME) {
    approachPose(led, current, target, 1 - Math.exp(-RATE * FRAME));
    cloth.head(torsoForwardKinematics(current, createFrames(figure), goal.stool > 0));
    const moving = await cloth.step(GRAVITY, FRAME, breeze);
    breeze = wind;
    if (moving) continue;
    if (!nudges--) break;
    breeze = { ...wind, speed: 1e-6 };
  }
  // 停稳的已经换到细网格上，吹着风的还在动作用的网格上；还原时按布点数认出是哪一张
  return cloth.positions.slice();
}

/** 写出 src/garment/baked/ 下的文件。参数为文件名的开头，只重算这些 */
export async function bakeGarments(only = ''): Promise<void> {
  mkdirSync(new URL('../src/garment/baked/', import.meta.url), { recursive: true });
  for (const { name, level, options, presets } of BAKED_DRESSES) {
    if (!name.startsWith(only)) continue;
    const start = performance.now();
    const { cloth, standing, restart } = await simulateStanding(options);
    writeFileSync(bakedFile(options.kind, level, 'standing'), standing);
    for (const preset of presets) {
      restart();
      writeFileSync(bakedFile(options.kind, level, preset), await simulatePosed(cloth, options, preset));
    }
    cloth.dispose();
    console.log(`${name} ${((performance.now() - start) / 1000).toFixed(1)}s`);
  }
}
