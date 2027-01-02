import file from './tinynedo-v3-w32.f16.bin?inline';

/** tinyNeDO v3 的预训练权重（来源见 docs/assets.md）：半精度，按下面的次序依次存放。这里按着色器的读取顺序重排 */

/** 各层 [名字, 输入数, 输出数]，与 network.wgsl 里的名字一致；输入数为 1 的是偏置和归一化系数 */
const LAYERS = [
  ['W1', 12, 32], ['B1', 1, 32], ['W2', 32, 32], ['B2', 1, 32], ['GAMMA1', 1, 32], ['BETA1', 1, 32],
  ['PROJ_W', 32, 32], ['PROJ_B', 1, 32], ['W3', 32, 64], ['B3', 1, 64], ['W4', 64, 32], ['B4', 1, 32],
  ['D1_W', 32, 32], ['D1_B', 1, 32], ['D2_W', 32, 4], ['D2_B', 1, 4],
  ['S1_W', 32, 32], ['S1_B', 1, 32], ['S2_W', 32, 4], ['S2_B', 1, 4],
  ['WC1_W', 32, 32], ['WC1_B', 1, 32], ['WC2_W', 32, 32], ['WC2_B', 1, 32],
  ['WS1_W', 32, 32], ['WS1_B', 1, 32], ['WS2_W', 32, 32], ['WS2_B', 1, 32],
] as const;

/**
 * 每 4 个输入 × 4 个输出合成一个 4×4 矩阵（列对应输入）：先排完一组输入的全部输出，再排下一组输入。
 * 偏置、归一化系数每 4 个通道占一列。at、from 为各层在重排后（以矩阵计）、在文件里的起点
 */
let matrices = 0, parameters = 0;
const layers = LAYERS.map(([name, inputs, outputs]) => {
  const at = matrices, from = parameters;
  matrices += inputs === 1 ? Math.ceil(outputs / 16) : (inputs / 4) * (outputs / 4);
  parameters += inputs * outputs;
  return { name, inputs, outputs, at, from };
});

/** 各层在权重缓冲里的起点，拼在 network.wgsl 前面 */
export const weightOffsets = layers.map(({ name, at }) => `const ${name} = ${at}u;\n`).join('');

/** 半精度的位模式转成数 */
function decodeHalf(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1, exponent = (bits >> 10) & 0x1f, fraction = bits & 0x3ff;
  return sign * (exponent ? 2 ** (exponent - 15) * (1 + fraction / 1024) : 2 ** -24 * fraction);
}

/** 按着色器的顺序排好的权重。half：显卡支持半精度时直接存位模式，否则转成单精度 */
export function packWeights(half: boolean): Uint16Array<ArrayBuffer> | Float32Array<ArrayBuffer> {
  const bytes = Uint8Array.from(atob(file.slice(file.indexOf(',') + 1)), (c) => c.charCodeAt(0));
  const stored = new Uint16Array(bytes.buffer);
  if (stored.length !== parameters) throw new Error('NeDO 权重文件与网络结构不符');
  const source = half ? stored : Float32Array.from(stored, decodeHalf);
  const packed = new (half ? Uint16Array : Float32Array)(matrices * 16);
  for (const { inputs, outputs, at, from } of layers) {
    for (let o = 0; o < outputs; o++) {
      if (inputs === 1) {
        packed[at * 16 + o] = source[from + o];
        continue;
      }
      for (let i = 0; i < inputs; i++) {
        const block = at + Math.floor(i / 4) * (outputs / 4) + Math.floor(o / 4);
        packed[block * 16 + (i % 4) * 4 + (o % 4)] = source[from + i * outputs + o];
      }
    }
  }
  return packed;
}
