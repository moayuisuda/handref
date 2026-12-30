import type { Local, Node, Wasm } from './wasmModule';
import type { Element } from './wgslTypes';

/** 构造 WebAssembly 表达式：选指令，折叠常量。f32 的运算对标量和 v128 都适用，一侧是标量时先铺满 */

export const isFloat = (el: Element) => el === 'f32' || el === 'float';
export const wasmOf = (el: Element): Wasm => (isFloat(el) ? 'f32' : 'i32');

export const constant = (type: Wasm, value: number): Node => ({ op: 'const', type, value, volatile: false });
export const int = (value: number) => constant('i32', value);
export const real = (value: number) => constant('f32', value);
export const wide = (values: number[]): Node => ({ op: 'vector', type: 'v128', values: [0, 1, 2, 3].map((i) => values[i] ?? 0), volatile: false });
export const get = (local: Local): Node => ({ op: 'get', type: local.type, local, volatile: local.mutable });
export const load = (type: Wasm, at: Node, offset: number): Node => ({ op: 'load', type, at, offset, volatile: true });
export const apply = (type: Wasm, code: number[], ...args: Node[]): Node => ({ op: 'apply', type, code, args, volatile: args.some((arg) => arg.volatile) });
export const isConst = (node: Node, value?: number) => node.op === 'const' && (value === undefined || node.value === value);

/** SIMD 指令：前缀 0xfd，编号按 LEB128 写，后面可以带立即数 */
const simd = (code: number, ...immediates: number[]) => [0xfd, ...(code < 0x80 ? [code] : [(code & 0x7f) | 0x80, code >> 7]), ...immediates];

// —— 向量与标量之间 ——

export function splat(node: Node): Node {
  if (node.type === 'v128') return node;
  return node.op === 'const' ? wide([node.value, node.value, node.value, node.value]) : apply('v128', simd(0x13), node);
}
export function lane(node: Node, i: number): Node {
  return node.op === 'vector' ? real(node.values[i]) : apply('f32', simd(0x1f, i), node);
}
export function withLane(node: Node, i: number, value: Node): Node {
  if (node.op === 'vector' && value.op === 'const') return wide(node.values.map((v, k) => (k === i ? value.value : v)));
  return apply('v128', simd(0x20, i), node, value);
}
/** 取 lanes 指定的四个分量，三维的第 4 个随意 */
export function shuffle(node: Node, lanes: number[]): Node {
  if (node.op === 'vector') return wide(lanes.map((i) => node.values[i]));
  const all = [0, 1, 2, 3].map((i) => lanes[i] ?? lanes[lanes.length - 1]);
  return apply('v128', simd(0x0d, ...all.flatMap((i) => [0, 1, 2, 3].map((byte) => 4 * i + byte))), node, node);
}
/** 由各分量拼成向量 */
export function compose(nodes: Node[]): Node {
  const fixed = nodes.some((node) => node.op === 'const');
  let out = fixed ? wide(nodes.map((node) => (node.op === 'const' ? node.value : 0))) : splat(nodes[0]);
  nodes.forEach((node, i) => {
    if (node.op !== 'const' && (fixed || (i > 0 && node !== nodes[0]))) out = withLane(out, i, node);
  });
  return out;
}

// —— 运算 ——

/** 每个运算符依次是 f32、i32、u32 的指令，与 v128 的 SIMD 编号 */
const ARITHMETIC: Record<string, [number, number, number, number?]> = {
  '+': [0x92, 0x6a, 0x6a, 0xe4], '-': [0x93, 0x6b, 0x6b, 0xe5], '*': [0x94, 0x6c, 0x6c, 0xe6], '/': [0x95, 0x6d, 0x6e, 0xe7], '%': [0, 0x6f, 0x70],
  '&': [0, 0x71, 0x71], '|': [0, 0x72, 0x72], '^': [0, 0x73, 0x73], '<<': [0, 0x74, 0x74], '>>': [0, 0x75, 0x76],
};
const COMPARE: Record<string, [number, number, number, number]> = {
  '==': [0x5b, 0x46, 0x46, 0x41], '!=': [0x5c, 0x47, 0x47, 0x42], '<': [0x5d, 0x48, 0x49, 0x43],
  '>': [0x5e, 0x4a, 0x4b, 0x44], '<=': [0x5f, 0x4c, 0x4d, 0x45], '>=': [0x60, 0x4e, 0x4f, 0x46],
};
export const isComparison = (op: string) => op in COMPARE;

const FOLD: Record<string, (a: number, b: number) => number> = {
  '+': (a, b) => a + b, '-': (a, b) => a - b, '*': (a, b) => a * b, '/': (a, b) => a / b, '%': (a, b) => a % b,
  '&': (a, b) => a & b, '|': (a, b) => a | b, '^': (a, b) => a ^ b, '<<': (a, b) => a << b, '>>': (a, b) => a >>> b,
  '==': (a, b) => Number(a === b), '!=': (a, b) => Number(a !== b), '<': (a, b) => Number(a < b), '>': (a, b) => Number(a > b), '<=': (a, b) => Number(a <= b), '>=': (a, b) => Number(a >= b),
};

/** 整数常量取成该类型的 32 位值 */
const wrap = (el: Element, value: number) => (el === 'u32' ? value >>> 0 : el === 'i32' ? value | 0 : isFloat(el) ? value : Math.trunc(value));

/** 比较两个 v128 得到掩码：成立的分量各位全为 1 */
export function operate(op: string, el: Element, a: Node, b: Node): Node {
  const codes = ARITHMETIC[op] ?? COMPARE[op];
  if (a.type === 'v128' || b.type === 'v128') {
    if (codes[3] === undefined) throw new Error(`WGSL: ${op} is not defined for vectors of ${el}`);
    return apply('v128', simd(codes[3]), splat(a), splat(b));
  }
  if (a.op === 'const' && b.op === 'const') {
    const value = FOLD[op](a.value, b.value);
    if (isComparison(op)) return int(value);
    // 乘积超出双精度能精确表示的整数时不折叠，留给 32 位乘法回绕
    if (isFloat(el) || Number.isSafeInteger(Math.trunc(value))) return constant(a.type, wrap(el, value));
  }
  if (!isFloat(el)) {
    if ((op === '+' || op === '-') && isConst(b, 0)) return a;
    if (op === '+' && isConst(a, 0)) return b;
    if (op === '*' && isConst(b, 1)) return a;
    if (op === '*' && isConst(a, 1)) return b;
  }
  const code = codes[isFloat(el) ? 0 : el === 'u32' ? 2 : 1];
  if (!code) throw new Error(`WGSL: ${op} is not defined for ${el}`);
  return apply(isComparison(op) ? 'i32' : a.type, [code], a, b);
}

/** f32 的单条指令：标量的操作码、v128 的 SIMD 编号 */
const FLOAT = {
  abs: [0x8b, 0xe0], neg: [0x8c, 0xe1], ceil: [0x8d, 0x67], floor: [0x8e, 0x68], round: [0x90, 0x6a], sqrt: [0x91, 0xe3], min: [0x96, 0xe8], max: [0x97, 0xe9],
} as const;
export function float(name: keyof typeof FLOAT, ...args: Node[]): Node {
  const [scalar, vector] = FLOAT[name];
  return args.some((arg) => arg.type === 'v128') ? apply('v128', simd(vector), ...args.map(splat)) : apply('f32', [scalar], ...args);
}

export function not(a: Node): Node {
  if (a.type === 'v128') return apply('v128', simd(0x4d), a);
  return a.op === 'const' ? int(Number(!a.value)) : apply('i32', [0x45], a);
}
/** when 为真取 a，否则取 b，两个都算。when 是掩码时逐个分量取 */
export function choose(when: Node, a: Node, b: Node): Node {
  if (when.op === 'const') return when.value ? a : b;
  if (when.type === 'v128') return apply('v128', simd(0x52), splat(a), splat(b), when);
  return apply(a.type, [0x1b], a, b, when);
}
/** 逻辑与、或。右侧要读内存时才短路：下标的范围可能靠左侧保证 */
export function both(a: Node, b: Node): Node {
  if (a.op === 'const') return a.value ? b : a;
  if (isConst(b, 1)) return a;
  return b.volatile ? { op: 'if', type: 'i32', when: a, then: b, otherwise: int(0), volatile: true } : apply('i32', [0x71], a, b);
}
export function either(a: Node, b: Node): Node {
  if (a.op === 'const') return a.value ? a : b;
  if (isConst(b, 0)) return a;
  return b.volatile ? { op: 'if', type: 'i32', when: a, then: int(1), otherwise: b, volatile: true } : apply('i32', [0x72], a, b);
}
/** 掩码的前 n 个分量是否有、是否全部成立 */
export function test(mask: Node, n: number, every: boolean): Node {
  return apply('i32', every ? simd(0xa3) : simd(0x53), n === 4 ? mask : shuffle(mask, [0, 1, 2, 2]));
}

export function negate(a: Node, el: Element): Node {
  if (a.op === 'const') return constant(a.type, -a.value);
  return isFloat(el) ? float('neg', a) : operate('-', el, int(0), a);
}

// —— 类型转换 ——

export function convert(node: Node, from: Element, to: Element): Node {
  if (from === to) return node;
  if (node.op === 'const') return constant(wasmOf(to), to === 'bool' ? Number(node.value !== 0) : wrap(to, node.value));
  if (to === 'bool') return operate('!=', from, node, constant(node.type, 0));
  if (isFloat(from) === isFloat(to)) return node;
  if (isFloat(to)) return apply('f32', [from === 'i32' ? 0xb2 : 0xb3], node);
  // 超出范围时取边界值，与 WGSL 相同
  return apply('i32', [0xfc, to === 'i32' ? 0 : 1], node);
}
/** 不改变二进制位 */
export const reinterpret = (node: Node, to: Element) => (node.type === wasmOf(to) ? node : apply(wasmOf(to), [isFloat(to) ? 0xbe : 0xbc], node));
