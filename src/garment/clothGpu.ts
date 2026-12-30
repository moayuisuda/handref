import { MAX_PARTS } from '../torso/partSet';
import type { GpuProblem } from './clothProtocol';
import { openCpuDevice } from './cpu/cpuDevice';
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
import motion from './shaders/motion.wgsl?raw';
import weave from './shaders/weave.wgsl?raw';
import stretch from './shaders/stretch.wgsl?raw';

/** 布料模拟的程序（WebGPU 计算着色器，shaders/）：编译，按变量名绑定缓冲。用不了 WebGPU 时由 CPU 运行同一份（cpu/） */

/**
 * 查找接触时每个点或边由几个线程分摊桶内的图元，调度和着色器共享。显卡上避免一个线程独自遍历最密集的格子；
 * CPU 依次执行各线程，分摊只会让周围的格子重复扫描。
 */
const SEARCH_LANES = { gpu: 16, cpu: 1 };
export const GRID_TABLE = 16384;

/** 对应 contactFind.wgsl 的 Grid，含一个分配计数器，Bucket 与 Entry 各占三个 u32。 */
export function gridBytes(capacity: number): number {
  return Uint32Array.BYTES_PER_ELEMENT * (1 + 3 * GRID_TABLE + 3 * capacity);
}

/** 人台的距离场（BodyField.ts 写入数据） */
export const field = `const JOINTS = ${TORSO_JOINT_COUNT}u;\nconst MAX_PARTS = ${MAX_PARTS}u;\n` + body;

/** 各着色器的入口与它用到的变量；绑定的编号取自着色器里的声明。SEARCH_LANES 随设备不同，编译时补上 */
const PROGRAMS = [
  {
    code: common + support + motion,
    kernels: {
      holdFabric: ['params', 'x', 'previous', 'grip'],
      pullFabric: ['params', 'x', 'velocity', 'grip'],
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
      dampInternal: ['params', 'range', 'value', 'edges', 'edgeRest'],
    },
  },
  {
    code: common + button,
    kernels: {
      solveButtons: ['params', 'x', 'closures'],
      releaseButtons: ['params', 'x', 'pulls', 'substep', 'velocity'],
    },
  },
  { code: common + weave, kernels: { solveWeave: ['range', 'x', 'elements'] } },
  { code: common + bend, kernels: { solveBends: ['params', 'range', 'x', 'hinges', 'hingeWeight'] } },
  {
    code: common + contactGeometry + `\nconst TABLE = ${GRID_TABLE}u;\n` + contactFind,
    kernels: {
      clearCrossings: ['params', 'counts', 'flags'],
      clearGrid: ['grid'],
      allocateGrid: ['grid'],
      packGrid: ['grid'],
      gridVertices: ['params', 'x', 'grid', 'flags', 'counts', 'velocity', 'led', 'moves', 'searched'],
      findCrowded: ['params', 'x', 'moves', 'restPosition', 'grid', 'flags'],
      gridFaces: ['params', 'x', 'moves', 'grid', 'balls', 'flags', 'faces'],
      findReached: ['params', 'x', 'moves', 'faces', 'counts', 'limbs', 'reached'],
      gridEdges: ['params', 'x', 'moves', 'grid', 'balls', 'flags', 'edges'],
      findCrossings: ['params', 'x', 'grid', 'balls', 'flags', 'faces', 'edges', 'counts', 'crossings'],
      findFaceContacts: ['params', 'x', 'moves', 'grid', 'balls', 'flags', 'faces', 'contacts', 'counts'],
      findEdgeContacts: ['params', 'x', 'moves', 'grid', 'balls', 'flags', 'edges', 'contacts', 'counts'],
      limitCounts: ['contacts', 'counts', 'crossings'],
    },
  },
  {
    code: common + support + contactGeometry + contactSolve,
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
      pushLimbs: ['params', 'x', 'sum', 'faces', 'counts', 'limbs', 'reached', 'substep'],
      pushBoard: ['params', 'x', 'sum', 'faces', 'substep'],
      applyFaces: ['params', 'x', 'sum'],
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

export class GpuOpenError extends Error {
  constructor(readonly problem: GpuProblem) {
    super(problem.detail);
  }
}

// 标准模式优先。部分移动设备仅在兼容模式下提供适配器，沿用相同的布料计算管线。
const REQUESTS: readonly (GPURequestAdapterOptions | undefined)[] = [
  { powerPreference: 'high-performance' },
  undefined,
  { featureLevel: 'compatibility' },
];

async function requestDevice(gpu: GPU | undefined): Promise<GPUDevice> {
  if (!gpu) throw new GpuOpenError({ reason: self.isSecureContext ? 'unsupported' : 'insecure', detail: 'WorkerNavigator.gpu missing' });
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
  throw new GpuOpenError({ reason, detail: attempts.join(' / ') });
}

/** 计算设备与编译好的程序，各件衣服共用 */
export class ClothGpu {
  private constructor(
    readonly device: GPUDevice,
    /** 在哪里计算 */
    readonly runsOn: 'gpu' | 'cpu',
    private readonly kernels: Map<string, Kernel>,
  ) {}

  get searchLanes(): number { return SEARCH_LANES[this.runsOn]; }

  static async open(gpu: GPU | undefined): Promise<ClothGpu> {
    const device = await requestDevice(gpu);
    try {
      return await ClothGpu.compile(device, 'gpu');
    } catch (error) {
      device.destroy();
      throw new GpuOpenError({ reason: 'pipeline', detail: String(error) });
    }
  }

  /** 由 CPU 运行同样的程序，给没有 WebGPU 的设备 */
  static openCpu(): Promise<ClothGpu> {
    return ClothGpu.compile(openCpuDevice(), 'cpu');
  }

  private static async compile(device: GPUDevice, runsOn: 'gpu' | 'cpu'): Promise<ClothGpu> {
    const kernels = new Map<string, Kernel>();
    await Promise.all(
      PROGRAMS.flatMap(({ code, kernels: entries }) => {
        const module = device.createShaderModule({ code: `const SEARCH_LANES = ${SEARCH_LANES[runsOn]}u;\n${code}` });
        const numbers = new Map(Array.from(code.matchAll(/@binding\((\d+)\) var<[^>]+> (\w+)/g), ([, binding, name]) => [name, Number(binding)]));
        return Object.entries(entries).map(async ([entryPoint, names]) => {
          const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } });
          kernels.set(entryPoint, { pipeline, bindings: names.map((name: string) => ({ name, binding: numbers.get(name)! })) });
        });
      }),
    );
    return new ClothGpu(device, runsOn, kernels);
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
