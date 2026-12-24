import { cpu, error, followPasses, pushes, samples, stats, timeFrame, warmup, type Snapshot } from './replay';
import { serialize } from 'node:v8';
import { readFileSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { Vector3 } from 'three';
import { expect, it, vi } from 'vitest';
import { ClothSimulation } from '../../src/garment/ClothSimulation';
import type { BoundKernel, ClothGpu } from '../../src/garment/clothGpu';
import { clothTopology, type Group } from '../../src/garment/clothTopology';
import { garmentSpec } from '../../src/garment/garments';
import { buildGarment } from '../../src/garment/pattern';
import { createTorsoPose, torsoPoseFromAngles } from '../../src/torso/joints';
import { torsoAnglesById } from '../../src/torso/presets';
import { createFrames, torsoForwardKinematics } from '../../src/torso/skeleton';

const dt = 1 / 60;
async function read(device: GPUDevice, source: GPUBuffer, size = source.size) {
  const out = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, out, 0, size);
    device.queue.submit([encoder.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    return out.getMappedRange().slice(0);
  } finally {
    out.destroy();
  }
}

const spec = garmentSpec('pleated', 'regular', 'female');
const mesh = buildGarment(spec);
const { edges, hinges } = clothTopology(mesh, mesh.positions, mesh.positions.length / 3, spec.fabric);
const active = (groups: Group[]) => groups.reduce((n, g) => n + g.count, 0);
const vertices = mesh.positions.length / 3;

type Buffers = Record<string, GPUBuffer>;
type Ranges = { edges: GPUBufferBinding[]; hinges: GPUBufferBinding[]; substeps: GPUBufferBinding[] };

// 用独立输出重放实际 WGSL，避免测试中的重复投影干扰下一帧的真实布料。
function reference(gpu: ClothGpu, buffers: Buffers, ranges: Ranges) {
  const { device } = gpu;
  const scratch = (source: GPUBuffer) => device.createBuffer({ size: source.size, usage: source.usage });
  const x = scratch(buffers.x), led = scratch(buffers.led), sum = scratch(buffers.sum);
  const bound = scratch(buffers.bound), touching = scratch(buffers.touching), fabricResult = scratch(buffers.x);
  const bind = (name: Parameters<ClothGpu['bind']>[0], extra = {}) =>
    gpu.bind(name, { ...buffers, x, led, sum, bound, touching, ...extra });
  const stretch = edges.groups.map(({ count }, i) => ({
    kernel: bind('solveStretch', { value: x, range: ranges.edges[i] }), count,
  }));
  const bends = hinges.groups.map(({ count }, i) => ({
    kernel: bind('solveBends', { range: ranges.hinges[i] }), count,
  }));
  const fabric = [...stretch, ...bends, ...[...stretch].reverse()];
  const measure = bind('measureStart'), follow = bind('followTogether');
  const apply = ranges.substeps.map(substep => bind('applyTogether', { substep }));
  const boundMoves = bind('boundMoves'), push = bind('pushApart');
  const applyPushes = ranges.substeps.map(substep => bind('applyPushes', { substep }));
  return {
    x, led, fabricResult, touching,
    async run(contacts: number, steps: number, repeats = steps) {
      const encoder = device.createCommandEncoder();
      for (let s = 0; s < repeats; s++) {
        encoder.copyBufferToBuffer(buffers.bound, 0, bound, 0, bound.size);
        encoder.copyBufferToBuffer(buffers.previous, 0, x, 0, x.size);
        encoder.copyBufferToBuffer(buffers.carried, 0, led, 0, led.size);
        let pass = encoder.beginComputePass();
        const dispatch = ({ pipeline, group }: BoundKernel, count: number) => {
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, group);
          pass.dispatchWorkgroups(Math.ceil(count / 64));
        };
        for (const { kernel, count } of fabric) dispatch(kernel, count);
        if (repeats === 1) {
          pass.end();
          encoder.copyBufferToBuffer(x, 0, fabricResult, 0, x.size);
          pass = encoder.beginComputePass();
        }
        dispatch(measure, contacts);
        for (let k = 0; k < followPasses(s); k++) {
          dispatch(follow, contacts);
          dispatch(apply[steps - 1], vertices);
        }
        dispatch(boundMoves, contacts);
        for (let k = 0; k < pushes; k++) {
          dispatch(push, contacts);
          dispatch(applyPushes[steps - 1], vertices);
        }
        pass.end();
      }
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
    },
    dispose() { for (const buffer of [x, led, sum, bound, touching, fabricResult]) buffer.destroy(); },
  };
}

async function sample(gpu: ClothGpu, buffers: Buffers, ref: ReturnType<typeof reference>, frame: number) {
  const download = (name: string, bytes?: number) => read(gpu.device, buffers[name], bytes);
  const [count, crossings] = new Uint32Array(await download('counts'));
  expect(count).toBeGreaterThan(0);
  expect(count * 16).toBeLessThan(buffers.contacts.size);
  const data: Record<string, ArrayBuffer> = {};
  for (const key of ['previous', 'restPosition', 'moves', 'searched', 'carried', 'params', 'hinges', 'hingeWeight', 'edges', 'edgeRest']) data[key] = await download(key);
  data.contacts = await download('contacts', count * 16);
  const module = new WebAssembly.Module(readFileSync('bench/cpu/node_modules/solver.wasm'));
  const steps = new Float32Array(data.params)[27];
  expect(steps).toBeGreaterThan(0);
  expect(mesh.overlap.length).toBe(0);
  await ref.run(count, steps, 1);
  const snapshot = { frame, ne: active(edges.groups), nh: active(hinges.groups), data, expected: await read(gpu.device, ref.x) };
  const cpuRun = cpu(module, snapshot);
  cpuRun.fabric();
  const initial = cpuRun.x.slice();
  cpuRun.measure();
  cpuRun.follow(0);
  cpuRun.push();
  const gpuLed = await read(gpu.device, ref.led);
  const deviations = {
    fabric: error(initial, await read(gpu.device, ref.fabricResult)),
    position: error(cpuRun.x, snapshot.expected),
    led: Math.max(...[0, 1, 2].map(i => error(cpuRun.led, gpuLed, 4, i))),
    separation: error(cpuRun.distance, await download('separationAtStart', count * 4)),
    signedGap: error(cpuRun.gaps, await download('gapAtStart', count * 16), 4, 3),
  };
  const compressed = cpuRun.touched.reduce((s, n) => s + n, 0);
  const weights = new Float32Array(await read(gpu.device, ref.touching, count * 16));
  const mask = new Uint8Array(count);
  for (let i = 0; i < weights.length; i += 4) if (weights[i] || weights[i+1] || weights[i+2] || weights[i+3]) mask[i / 4] = 1;
  const mismatch = mask.reduce((sum, flag, i) => sum + Number(flag !== cpuRun.touched[i]), 0);
  console.log({ frame, count, crossings, steps, compressed, mismatch, deviations });
  expect(mismatch).toBe(0);
  expect(compressed).toBeGreaterThan(0);
  // 核对每个分量，不允许正负误差在平均时相互抵消。单位米。
  for (const [name, delta] of Object.entries(deviations)) expect(delta, name).toBeLessThan(1e-5);

  const totals: number[] = [], gpuTimes: number[] = [], push: number[] = [];
  for (let run = -warmup; run < samples; run++) {
    const { elapsed, pushing } = timeFrame(cpuRun);
    const end = performance.now();
    await ref.run(count, steps);
    const done = performance.now();
    if (run < 0) continue;
    totals.push(elapsed);
    push.push(pushing);
    gpuTimes.push(done - end);
  }
  console.log({ frame, cpu: stats(totals), gpu: stats(gpuTimes), push: stats(push) });
  return snapshot;
}

it.runIf(process.env.CLOTH_PILOT === '1')('百褶裙从站立到侧坐，同一份约束在 CPU SIMD 与 WebGPU 上重放', async () => {
  const { gpu } = await import('../../test/gpu');
  const gravity = new Vector3(0, -9.8, 0);
  const target = torsoForwardKinematics(torsoPoseFromAngles(torsoAnglesById('sit'), createTorsoPose()), createFrames(mesh.figure), 'board');
  // 观察真实绑定，不替换任何着色器、求解器或物理输入。
  const spy = vi.spyOn(gpu, 'bind');
  const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
  const bindings = spy.mock.calls.slice();
  spy.mockRestore();
  const rangesOf = (key: string) => bindings.filter(([name]) => name === key).map(([, args]) => args.range as GPUBufferBinding);
  const buffers = bindings.find(([name]) => name === 'measureStart')![1] as Buffers;
  const ref = reference(gpu, buffers, {
    edges: rangesOf('solveStretch'), hinges: rangesOf('solveBends'),
    substeps: bindings.filter(([name]) => name === 'applyPushes').map(([, args]) => args.substep as GPUBufferBinding),
  });
  console.log({ host: cpus()[0]?.model, adapter: gpu.device.adapterInfo, vertices, edges: active(edges.groups), hinges: active(hinges.groups) });
  try {
    const restart = await cloth.prepareStanding(gravity);
    restart(target);
    cloth.head(target);
    const travel = cloth.body.travelTo(target);
    const frames: number[] = [];
    const snapshots: Snapshot[] = [];
    let halfway = false, seated = false;
    for (let frame = 1; frame <= 240; frame++) {
      const start = performance.now();
      if (!await cloth.step(gravity, dt)) break;
      frames.push(performance.now() - start);
      const left = cloth.body.travelTo(target);
      if (frame === 1 || (!halfway && left < travel / 2) || (!seated && left < 1e-6)) {
        snapshots.push(await sample(gpu, buffers, ref, frame));
        halfway ||= left < travel / 2;
        seated ||= left < 1e-6;
      }
    }
    expect(seated).toBe(true);
    expect(snapshots).toHaveLength(3);
    writeFileSync('bench/cpu/node_modules/samples.bin', serialize(snapshots));
    console.log({ activeFrames: frames.length, fullWebGPU: stats(frames) });
  } finally {
    ref.dispose();
    cloth.dispose();
  }
});
