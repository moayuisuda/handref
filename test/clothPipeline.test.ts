import { Vector3 } from 'three';
import { beforeAll, describe, expect, it } from 'vitest';
import { wrappedLimbs } from '../src/garment/limbContact';
import { BodyField } from '../src/garment/BodyField';
import { ClothGpu, field as bodyField } from '../src/garment/clothGpu';
import { ClothSimulation } from '../src/garment/ClothSimulation';
import { garmentSpec, sizedGarment } from '../src/garment/garments';
import { buildGarment } from '../src/garment/pattern';
import { BodyShape } from '../src/torso/bodyShape';
import { createTorsoPose, torsoPoseFromAngles } from '../src/torso/joints';
import { torsoAnglesById } from '../src/torso/presets';
import { createFrames, torsoForwardKinematics } from '../src/torso/skeleton';
import common from '../src/garment/shaders/common.wgsl?raw';
import { selfCrossings } from './selfIntersection';
import { instance } from './webgpu';

const gravity = new Vector3(0, -9.8, 0);
let gpu: ClothGpu;
beforeAll(async () => {
  gpu = await ClothGpu.open(instance);
});

/** 各点的均方根速度（米 / 秒） */
const rms = (velocity: Float32Array) => Math.sqrt(velocity.reduce((sum, v) => sum + v * v, 0) / (velocity.length / 3));
const meshOf = (kind: 'trousers' | 'shirt' | 'daxiushan') => buildGarment(sizedGarment(garmentSpec(kind, 'regular', 'female'), null));

describe('显卡上的人台距离场', () => {
  /** 在显卡上求各点（xyz，w 为第几个姿态）的距离 */
  async function distances(field: BodyField, points: Float32Array<ArrayBuffer>, grounded: boolean): Promise<Float32Array> {
    const { device } = gpu;
    const code = `${common}\n${bodyField}
      @group(0) @binding(0) var<uniform> params: Params;
      @group(0) @binding(1) var<storage, read_write> points: array<vec4f>;
      @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
        let p = points[id.x];
        var all = PartSet();
        for (var k = 0u; k < body.count; k++) { all[k / 32u] |= 1u << (k % 32u); }
        let pose = u32(p.w);
        measure(pose, p.xyz, all);
        let k = foldAt(pose, p.xyz, all);
        if (k != NO_FOLD) { opposite = body.folds[k].distal; }
        points[id.x].w = bodyDistance(pose, p.xyz, all);
        if (k != NO_FOLD) {
          opposite = ~opposite;
          points[id.x].w = min(points[id.x].w, bodyDistance(pose, p.xyz, all));
        }
      }`;
    const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }) } });
    const buffer = (data: ArrayBuffer, usage: number) => {
      const out = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      device.queue.writeBuffer(out, 0, data);
      return out;
    };
    const params = new Float32Array(64);
    params[11] = grounded ? 0 : -1e3;
    const storage = buffer(points.buffer, GPUBufferUsage.STORAGE);
    const buffers = [[0, buffer(params.buffer, GPUBufferUsage.UNIFORM)], [1, storage], [7, buffer(field.data, GPUBufferUsage.STORAGE)]] as const;
    const readback = device.createBuffer({ size: points.byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: buffers.map(([binding, b]) => ({ binding, resource: { buffer: b } })) }));
    pass.dispatchWorkgroups(points.length / 4);
    pass.end();
    encoder.copyBufferToBuffer(storage, 0, readback, 0, points.byteLength);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    return new Float32Array(readback.getMappedRange().slice(0)).filter((_, i) => i % 4 === 3);
  }

  it.each([['trousers', 'squat'], ['trousers', 'seiza'], ['shirt', 'akimbo'], ['daxiushan', 'akimbo+squat']] as const)('与 CPU 的人台一致，含弯起的关节两侧和帧初、帧末的姿态（%s %s）', async (kind, pose) => {
    const { figure, stand, bind, positions, index } = meshOf(kind);
    // 全身人台的姿势由上身、下身两个预设相加：手肘、膝窝同时弯起
    const anglesOf = (id: string) => id.split('+').map(torsoAnglesById).reduce((a, b) => a.map((v, i) => v + b[i]));
    const frames = (id: string) => torsoForwardKinematics(torsoPoseFromAngles(id === 'stand' ? stand : anglesOf(id), createTorsoPose()), createFrames(figure));
    const room = { crevice: 0.005, underfoot: 0.012, wrapped: wrappedLimbs(bind, positions, index) }, from = frames('stand'), to = frames(pose);
    const field = new BodyField(figure, room);
    field.move(new BodyShape(figure, room).setPose(from).setPose(to), 0);
    const ends = [from, to].map((pose) => new BodyShape(figure, room).setPose(pose));
    // 在关节周围的格点上取样：两侧压平、平滑合并都在那里
    const points: number[] = [], expected: number[] = [];
    ends.forEach((shape, end) => shape.pose.p.forEach((p) => {
      for (let i = 0; i < 125; i++) {
        const at = [i % 5, Math.floor(i / 5) % 5, Math.floor(i / 25)].map((k, axis) => p.getComponent(axis) + (k - 2) * 0.031 + 0.003);
        points.push(...at, end);
        expected.push(shape.distance(Math.fround(at[0]), Math.fround(at[1]), Math.fround(at[2])));
      }
    }));
    const actual = await distances(field, new Float32Array(points), figure.grounded);
    expect(Math.max(...expected.map((d, i) => Math.abs(d - actual[i])))).toBeLessThan(2e-5);
  });
});

describe('连续提交', () => {
  it('西裤下蹲：结果与等待的快慢无关，停稳后没有残余的抖动，布面不穿过自己', async () => {
    const mesh = meshOf('trousers');
    const cloth = new ClothSimulation(gpu, mesh, garmentSpec('trousers', 'regular', 'female').fabric);
    try {
      const restart = await cloth.prepareStanding(gravity);
      const squat = torsoForwardKinematics(torsoPoseFromAngles(torsoAnglesById('squat'), createTorsoPose()), createFrames(mesh.figure));
      const play = async (pause: (frame: number) => number) => {
        restart();
        cloth.head(squat);
        const speeds: number[] = [];
        for (let f = 0; f < 240; f++) {
          if (!await cloth.stream(gravity, 1 / 60)) return { speeds, positions: cloth.positions.slice() };
          speeds.push(rms(cloth['solver'].velocity));
          await new Promise((done) => setTimeout(done, pause(f)));
        }
        throw new Error('布没有静止下来');
      };
      const steady = await play(() => 0);
      // 停下时最后一帧也要显示出来
      expect(cloth.body.travelTo(cloth.pose)).toBe(0);
      // 子步间来回跳的速度从每帧的位移看不出来，但会放大查找碰撞的范围
      expect(steady.speeds.at(-1)).toBeLessThan(0.02);
      expect(selfCrossings(steady.positions, mesh.index)).toHaveLength(0);
      const uneven = await play((f) => (f * 7) % 30);
      expect(uneven.positions).toEqual(steady.positions);
    } finally {
      cloth.dispose();
    }
  });
});
