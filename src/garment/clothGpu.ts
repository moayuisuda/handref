import { MAX_PARTS } from '../torso/partSet';
import { TORSO_JOINT_COUNT } from '../torso/skeleton';
import body from './shaders/body.wgsl?raw';
import bodyContact from './shaders/bodyContact.wgsl?raw';
import button from './shaders/button.wgsl?raw';
import bend from './shaders/bend.wgsl?raw';
import shared from './shaders/common.wgsl?raw';
import contactFind from './shaders/contactFind.wgsl?raw';
import contactGeometry from './shaders/contactGeometry.wgsl?raw';
import contactSolve from './shaders/contactSolve.wgsl?raw';
import support from './shaders/support.wgsl?raw';
import motion from './shaders/motion.wgsl?raw';
import weave from './shaders/weave.wgsl?raw';
import stretch from './shaders/stretch.wgsl?raw';

/** 布料模拟在显卡上运行的程序（WebGPU 计算着色器，shaders/）：编译，按变量名绑定缓冲 */

/** 每个点或边分摊桶内图元的线程数，调度和着色器共享。 */
export const SEARCH_LANES = 16;
/** 逐对处理接触时每个布点派几个线程。接触数常是布点数的十几倍，线程太少时各自要串行等好几对的读取。 */
export const CONTACT_LANES = 8;
export const GRID_TABLE = 16384;
/** 接触位移以 10 纳米为单位逐对取整。 */
export const DISPLACEMENT_SCALE = 1e8;
/** uniform 偏移按 256 字节对齐，每个约束组占四个 u32。 */
export const UNIFORM_STRIDE = 256;
export const GROUPS_PER_BATCH = UNIFORM_STRIDE / (4 * Uint32Array.BYTES_PER_ELEMENT);

// common.wgsl 也供独立的人台距离场使用，依赖批次容量的声明只在布料程序中拼入。
const common = shared + 'alias ConstraintBatch = array<ConstraintGroup, GROUPS_PER_BATCH>;\n';

export function batchWidth({ limits }: GPUDevice): number {
  return Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeInvocationsPerWorkgroup);
}

/** 对应 contactFind.wgsl 的 Grid，含一个分配计数器，Bucket 与 Entry 各占三个 u32。 */
export function gridBytes(capacity: number): number {
  return Uint32Array.BYTES_PER_ELEMENT * (1 + 3 * GRID_TABLE + 3 * capacity);
}

/** 人台的距离场（BodyField.ts 写入数据） */
export const field = `const JOINTS = ${TORSO_JOINT_COUNT}u;\nconst MAX_PARTS = ${MAX_PARTS}u;\n` + body;

const bendBindings = ['params', 'ranges', 'x', 'hinges', 'hingeWeight'] as const;

/** 各着色器的入口与它用到的变量；绑定的编号取自着色器里的声明 */
const PROGRAMS = [
  {
    code: common + support + motion,
    kernels: {
      holdFabric: ['params', 'x', 'previous', 'plane', 'sweep', 'grip'],
      pullFabric: ['params', 'x', 'velocity', 'plane', 'sweep', 'grip'],
      integrate: ['params', 'x', 'previous', 'velocity', 'anchor', 'carried', 'push', 'substep'],
      constrain: ['params', 'x', 'previous', 'anchor', 'carried', 'anchorNormal', 'slide', 'plane', 'sweep', 'substep'],
      updateVelocity: ['params', 'x', 'previous', 'velocity'],
    },
  },
  {
    code: common + field + bodyContact,
    kernels: {
      findBody: ['params', 'x', 'velocity', 'carried', 'touched', 'plane', 'sweep', 'body'],
    },
  },
  {
    code: common + stretch,
    kernels: {
      limitStretch: ['params', 'range', 'value', 'edges', 'edgeRest'],
      solveStretch: ['params', 'range', 'value', 'edges', 'edgeRest'],
      forkStretch: ['params', 'value', 'mirrored'],
      mergeStretch: ['params', 'value', 'mirrored'],
      transport: ['range', 'value', 'edges', 'edgeRest', 'x'],
      dampInternal: ['params', 'ranges', 'value', 'edges', 'edgeRest'],
    },
  },
  {
    code: common + button,
    kernels: {
      solveButtons: ['params', 'x', 'closures'],
      releaseButtons: ['params', 'x', 'pulls', 'substep', 'velocity'],
    },
  },
  { code: common + weave, kernels: { solveWeave: ['params', 'ranges', 'x', 'elements'] } },
  { code: common + bend, kernels: { solveBends: bendBindings, solveElasticBends: bendBindings } },
  {
    code: common + contactGeometry + `\nconst TABLE = ${GRID_TABLE}u;\nconst SEARCH_LANES = ${SEARCH_LANES}u;\n` + contactFind,
    kernels: {
      clearCrossings: ['params', 'counts', 'flags'],
      clearGrid: ['grid'],
      allocateGrid: ['grid'],
      packGrid: ['grid'],
      gridVertices: ['params', 'x', 'grid', 'flags', 'counts', 'velocity', 'led', 'moves', 'searched'],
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
    code: common + support + contactGeometry + `const FIXED = ${DISPLACEMENT_SCALE}.0;\n` + contactSolve,
    kernels: {
      followDrag: ['params', 'x', 'velocity', 'led', 'carried'],
      sweepDrag: ['x', 'previous', 'contacts', 'counts', 'sum', 'gapAtStart', 'separationAtStart', 'carried'],
      limitDrag: ['params', 'x', 'previous', 'sum', 'carried'],
      followAnchors: ['params', 'carried', 'led'],
      measureStart: ['previous', 'contacts', 'counts', 'separationAtStart', 'gapAtStart'],
      followTogether: ['separationAtStart', 'previous', 'contacts', 'counts', 'sum', 'led'],
      applyTogether: ['params', 'sum', 'led', 'previous', 'substep'],
      boundMoves: ['separationAtStart', 'led', 'contacts', 'counts', 'bound', 'touching'],
      pushApart: ['params', 'x', 'led', 'gapAtStart', 'contacts', 'counts', 'sum', 'touching', 'restPosition'],
      untangle: ['params', 'x', 'counts', 'sum', 'crossings', 'edges', 'faces', 'opposite'],
      applyPushes: ['params', 'x', 'previous', 'led', 'sum', 'bound', 'searched', 'moves', 'substep'],
      dampContacts: ['params', 'x', 'contacts', 'counts', 'sum', 'touching', 'velocity', 'restPosition'],
      applyDamping: ['params', 'sum', 'velocity', 'bound'],
      pushLimbs: ['params', 'affected', 'x', 'sum', 'faces', 'limbs', 'substep'],
      pushBoard: ['params', 'affected', 'x', 'sum', 'faces', 'substep'],
      applyFaces: ['params', 'affected', 'x', 'sum'],
    },
  },
] as const satisfies { code: string; kernels: Record<string, readonly string[]> }[];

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

async function requestDevice(gpu: GPU): Promise<GPUDevice> {
  const attempts: string[] = [];
  let reason: 'adapter' | 'device' = 'adapter';
  for (const options of REQUESTS) {
    const mode = options?.powerPreference ?? options?.featureLevel ?? 'default';
    try {
      const adapter = await (options ? gpu.requestAdapter(options) : gpu.requestAdapter());
      if (adapter) {
        reason = 'device';
        return await adapter.requestDevice();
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
  private constructor(
    readonly device: GPUDevice,
    private readonly kernels: Map<string, Kernel>,
  ) {}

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
    const constants = `const BATCH_WIDTH = ${batchWidth(device)}u;\nconst GROUPS_PER_BATCH = ${GROUPS_PER_BATCH}u;\n`;
    await Promise.all(
      PROGRAMS.flatMap(({ code, kernels: entries }) => {
        const module = device.createShaderModule({ code: constants + code });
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
