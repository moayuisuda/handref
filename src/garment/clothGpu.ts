import { MAX_PARTS } from '../torso/partSet';
import { TORSO_JOINT_COUNT } from '../torso/skeleton';
import body from './shaders/body.wgsl?raw';
import bodyContact from './shaders/bodyContact.wgsl?raw';
import button from './shaders/button.wgsl?raw';
import bend from './shaders/bend.wgsl?raw';
import common from './shaders/common.wgsl?raw';
import contactFind from './shaders/contactFind.wgsl?raw';
import contactGeometry from './shaders/contactGeometry.wgsl?raw';
import contactSolve from './shaders/contactSolve.wgsl?raw';
import support from './shaders/support.wgsl?raw';
import detour from './shaders/detour.wgsl?raw';
import force from './shaders/force.wgsl?raw';
import membrane from './shaders/membrane.wgsl?raw';
import motion from './shaders/motion.wgsl?raw';
import network from './nedo/network.wgsl?raw';
import { packWeights, weightOffsets } from './nedo/weights';

/** 布料模拟在显卡上运行的程序（WebGPU 计算着色器，shaders/）：编译，按变量名绑定缓冲 */

/** 每个点或边分摊桶内图元的线程数，调度和着色器共享。 */
export const SEARCH_LANES = 16;
export const GRID_TABLE = 16384;
/** 对应 contactFind.wgsl 的 Grid，含一个分配计数器，Bucket 与 Entry 各占三个 u32。 */
export function gridBytes(capacity: number): number {
  return Uint32Array.BYTES_PER_ELEMENT * (1 + 3 * GRID_TABLE + 3 * capacity);
}

/** 人台的距离场（BodyField.ts 写入数据） */
export const field = `const JOINTS = ${TORSO_JOINT_COUNT}u;\nconst MAX_PARTS = ${MAX_PARTS}u;\n` + body;

/** 各着色器的入口与它用到的变量；绑定的编号取自着色器里的声明 */
const PROGRAMS = [
  {
    code: common + support + force + detour + motion,
    kernels: {
      aimGrip: ['params', 'x', 'bodies', 'grip'],
      holdFabric: ['x', 'goal', 'grip'],
      predict: ['params', 'x', 'previous', 'velocity', 'push', 'goal'],
      ride: ['params', 'x', 'previous', 'tethers', 'riders', 'substep', 'candidate'],
      giveWay: ['params', 'candidate', 'detour'],
      shortenRide: ['params', 'x', 'candidate', 'fraction'],
      commitRide: ['params', 'x', 'candidate'],
      proposeStart: ['params', 'velocity', 'push', 'goal', 'candidate'],
      gatherGradient: ['params', 'tethers', 'x', 'previous', 'goal', 'candidate', 'gradient', 'force', 'bodies', 'substep'],
      propose: ['params', 'x', 'candidate', 'direction', 'pace', 'previous', 'tethers', 'bodies', 'substep'],
      constrainStart: ['params', 'candidate', 'previous', 'tethers', 'bodies', 'substep'],
      applyDetour: ['params', 'candidate', 'detour', 'searched', 'moves', 'substep'],
      commitStart: ['params', 'x', 'candidate', 'fraction'],
      commit: ['params', 'x', 'candidate', 'fraction', 'gradient', 'lastGradient', 'lastMove'],
      updateVelocity: ['params', 'x', 'previous', 'velocity', 'push'],
    },
  },
  {
    code: common + field + bodyContact,
    kernels: {
      findBody: ['params', 'x', 'velocity', 'tethers', 'touched', 'bodies', 'body'],
    },
  },
  {
    code: common + force + button,
    kernels: {
      fastenButtons: ['params', 'x', 'closures', 'force'],
      releaseButtons: ['params', 'x', 'pulls', 'substep', 'velocity', 'goal'],
    },
  },
  { code: common + force + membrane + bend, kernels: { deform: ['params', 'x', 'previous', 'elements', 'hinges', 'hingeWeight', 'force'] } },
  {
    code: common + contactGeometry + `\nconst TABLE = ${GRID_TABLE}u;\nconst SEARCH_LANES = ${SEARCH_LANES}u;\n` + contactFind,
    kernels: {
      clearCrossings: ['params', 'counts', 'flags'],
      clearGrid: ['grid'],
      allocateGrid: ['grid'],
      packGrid: ['grid'],
      gridVertices: ['params', 'x', 'grid', 'flags', 'counts', 'velocity', 'tethers', 'moves', 'searched'],
      findCrowded: ['params', 'x', 'moves', 'restPosition', 'grid', 'flags'],
      gridFaces: ['params', 'x', 'moves', 'grid', 'balls', 'flags', 'faces'],
      gridEdges: ['params', 'x', 'moves', 'grid', 'balls', 'flags', 'edges'],
      findCrossings: ['params', 'x', 'grid', 'balls', 'flags', 'faces', 'edges', 'counts', 'crossings'],
      findFaceContacts: ['params', 'x', 'moves', 'grid', 'balls', 'flags', 'faces', 'contacts', 'counts'],
      findEdgeContacts: ['params', 'x', 'moves', 'grid', 'balls', 'flags', 'edges', 'contacts', 'counts'],
      limitCounts: ['contacts', 'counts', 'crossings'],
    },
  },
  {
    code: common + support + force + detour + contactGeometry + contactSolve,
    kernels: {
      pressContacts: ['params', 'x', 'previous', 'contacts', 'counts', 'restPosition', 'force'],
      makeWay: ['x', 'candidate', 'contacts', 'counts', 'detour'],
      holdBack: ['x', 'candidate', 'contacts', 'counts', 'fraction'],
      slideAlong: ['x', 'candidate', 'contacts', 'counts', 'detour'],
      truncate: ['x', 'candidate', 'contacts', 'counts', 'fraction'],
      untangle: ['params', 'x', 'counts', 'crossings', 'edges', 'faces', 'opposite', 'force'],
      pressAround: ['params', 'x', 'previous', 'contacts', 'counts', 'restPosition', 'faces', 'limbs', 'substep', 'force'],
      pushBoard: ['params', 'x', 'faces', 'substep', 'force'],
    },
  },
  {
    code: weightOffsets + network,
    kernels: {
      measureGradient: ['net', 'gradient', 'pace'],
      encodeNodes: ['net', 'gradient', 'lastGradient', 'lastMove', 'weights', 'nodes', 'pace'],
      passCoarse: ['net', 'weights', 'nodes', 'graph', 'clusters', 'supers'],
      decodeNodes: ['net', 'weights', 'nodes', 'graph', 'clusters', 'direction', 'pooled', 'pace'],
      scaleStep: ['net', 'weights', 'pooled', 'pace'],
    },
  },
] as const satisfies { code: string; kernels: Record<string, readonly string[]> }[];

/** 网络用的数：显卡支持时取半精度，算得更快 */
const real = (half: boolean) =>
  `${half ? 'enable f16;\n' : ''}alias real = ${half ? 'f16' : 'f32'};\nalias Vec = vec4<real>;\nalias Mat = mat4x4<real>;\nalias Pair = mat2x4<real>;\n`;

type KernelsOf<P> = P extends { kernels: infer K } ? keyof K : never;
export type KernelName = KernelsOf<(typeof PROGRAMS)[number]>;

interface Kernel {
  pipeline: GPUComputePipeline;
  bindings: { name: string; binding: number }[];
}

/** 一次派发：程序与绑好的缓冲 */
export interface BoundKernel {
  pipeline: GPUComputePipeline;
  group: GPUBindGroup;
}

/** 分清浏览器没有提供适配器、设备创建失败和着色器编译失败。 */
export class GpuOpenError extends Error {
  constructor(readonly reason: 'adapter' | 'device' | 'pipeline', detail: string) {
    super(detail);
  }
}

// 标准模式优先。部分移动设备仅在兼容模式下提供适配器，沿用相同的布料计算管线。
const REQUESTS: readonly (GPURequestAdapterOptions | undefined)[] = [
  { powerPreference: 'high-performance' },
  undefined,
  { featureLevel: 'compatibility' },
];

const HALF = 'shader-f16';

async function requestDevice(gpu: GPU): Promise<GPUDevice> {
  const attempts: string[] = [];
  let reason: 'adapter' | 'device' = 'adapter';
  for (const options of REQUESTS) {
    const mode = options?.powerPreference ?? options?.featureLevel ?? 'default';
    try {
      const adapter = await (options ? gpu.requestAdapter(options) : gpu.requestAdapter());
      if (adapter) {
        reason = 'device';
        return await adapter.requestDevice({ requiredFeatures: adapter.features.has(HALF) ? [HALF] : [] });
      }
      attempts.push(`${mode}: no adapter`);
    } catch (error) {
      attempts.push(`${mode}: ${String(error)}`);
    }
  }
  throw new GpuOpenError(reason, attempts.join(' / '));
}

/** 显卡设备与编译好的程序，各件衣服共用 */
export class ClothGpu {
  /** 神经优化器的网络权重 */
  readonly weights: GPUBuffer;
  /** 网络里一个数占几个字节 */
  readonly realBytes: number;

  private constructor(
    readonly device: GPUDevice,
    private readonly kernels: Map<string, Kernel>,
  ) {
    const packed = packWeights(device.features.has(HALF));
    this.realBytes = packed.BYTES_PER_ELEMENT;
    this.weights = device.createBuffer({ size: packed.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.weights, 0, packed);
  }

  static async open(gpu: GPU): Promise<ClothGpu> {
    const device = await requestDevice(gpu);
    try {
      return await ClothGpu.compile(device);
    } catch (error) {
      device.destroy();
      throw new GpuOpenError('pipeline', String(error));
    }
  }

  private static async compile(device: GPUDevice): Promise<ClothGpu> {
    const kernels = new Map<string, Kernel>();
    const prelude = real(device.features.has(HALF));
    await Promise.all(
      PROGRAMS.flatMap(({ code, kernels: entries }) => {
        const module = device.createShaderModule({ code: prelude + code });
        const numbers = new Map(Array.from(code.matchAll(/@binding\((\d+)\) var<[^>]+> (\w+)/g), ([, binding, name]) => [name, Number(binding)]));
        return Object.entries(entries).map(async ([entryPoint, names]) => {
          const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } });
          kernels.set(entryPoint, { pipeline, bindings: names.map((name: string) => ({ name, binding: numbers.get(name)! })) });
        });
      }),
    );
    return new ClothGpu(device, kernels);
  }

  /** 把缓冲按变量名绑到程序上 */
  bind(name: KernelName, buffers: Record<string, GPUBuffer | GPUBufferBinding>): BoundKernel {
    const { pipeline, bindings } = this.kernels.get(name)!;
    const entries = bindings.map(({ name, binding }) => {
      const buffer = buffers[name];
      return { binding, resource: 'buffer' in buffer ? buffer : { buffer } };
    });
    return { pipeline, group: this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }) };
  }
}
