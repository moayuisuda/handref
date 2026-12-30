import type { Node } from './wasmModule';
import { convert } from './wasmNodes';
import type { Expr, Module, TypeName } from './wgslParser';

/** WGSL 的类型与它们在缓冲里的布局。编译时拆成各自占一个局部变量的部分，这里给出每个部分的类型与偏移 */

/** int、float 是没写后缀的字面量，与另一侧的类型相同 */
export type Element = 'f32' | 'i32' | 'u32' | 'bool' | 'int' | 'float';

export type Type =
  | { k: 'scalar'; el: Element }
  | { k: 'vector'; n: number; el: Element }
  /** 按列存放，每列 3 个数 */
  | { k: 'matrix'; column: Type }
  /** count 为空时长度由缓冲大小决定 */
  | { k: 'array'; of: Type; count?: number }
  | { k: 'struct'; name: string; members: { name: string; type: Type; offset: number; part: number }[]; size: number; align: number };

export const scalar = (el: Element): Type => ({ k: 'scalar', el });
export const vector = (n: number, el: Element): Type => ({ k: 'vector', n, el });

const ALIASES: Record<string, Type> = {
  f32: scalar('f32'), i32: scalar('i32'), u32: scalar('u32'), bool: scalar('bool'),
  mat3x3f: { k: 'matrix', column: vector(3, 'f32') },
};
for (const n of [2, 3, 4]) {
  for (const [suffix, el] of [['f', 'f32'], ['i', 'i32'], ['u', 'u32']] as const) ALIASES[`vec${n}${suffix}`] = vector(n, el);
}

const roundUp = (value: number, step: number) => Math.ceil(value / step) * step;

export function alignOf(type: Type): number {
  if (type.k === 'scalar') return 4;
  if (type.k === 'vector') return type.n === 2 ? 8 : 16;
  if (type.k === 'matrix') return 16;
  return type.k === 'array' ? alignOf(type.of) : type.align;
}

export function sizeOf(type: Type): number {
  if (type.k === 'scalar') return 4;
  if (type.k === 'vector') return type.n * 4;
  if (type.k === 'matrix') return 48;
  return type.k === 'array' ? strideOf(type.of) * (type.count ?? 0) : type.size;
}

/** 数组相邻两项相隔多少字节 */
export const strideOf = (type: Type) => roundUp(sizeOf(type), alignOf(type));

/** 三维、四维的 f32 向量整个放进一个 v128，其余的向量逐个分量放 */
export const packed = (type: Type) => type.k === 'vector' && type.n > 2 && type.el === 'f32';

/** 按次序列出类型拆成的部分。lanes：v128 里有几个数，标量为 1 */
export function parts(type: Type, offset = 0): { el: Element; offset: number; lanes: number }[] {
  switch (type.k) {
    case 'scalar': return [{ el: type.el, offset, lanes: 1 }];
    case 'vector':
      if (packed(type)) return [{ el: 'f32', offset, lanes: type.n }];
      return Array.from({ length: type.n }, (_, i) => ({ el: type.el, offset: offset + 4 * i, lanes: 1 }));
    case 'matrix': return [0, 1, 2].flatMap((c) => parts(type.column, offset + 16 * c));
    case 'array': {
      if (type.count === undefined) throw new Error('WGSL: a runtime-sized array has no value');
      return Array.from({ length: type.count }, (_, i) => parts(type.of, offset + strideOf(type.of) * i)).flat();
    }
    case 'struct': return type.members.flatMap((member) => parts(member.type, offset + member.offset));
  }
}

/** 把源码里写的类型解析成 Type。constant：求常量表达式，用于数组长度 */
export function typeResolver(module: Module, constant: (expr: Expr) => number): (name: TypeName) => Type {
  const known = new Map(Object.entries(ALIASES));

  function resolve({ name, args }: TypeName): Type {
    const [first, second] = args;
    if (name === 'atomic') return resolve(typeOf(first));
    if (name === 'array') return { k: 'array', of: resolve(typeOf(first)), count: second && constant(second) };
    const found = known.get(name);
    if (found) return found;
    const alias = module.aliases.get(name);
    const type = alias ? resolve(alias) : structure(name);
    known.set(name, type);
    return type;
  }

  function structure(name: string): Type {
    const declared = module.structs.get(name);
    if (!declared) throw new Error(`WGSL: unknown type ${name}`);
    let size = 0, align = 4, part = 0;
    const members = declared.map((member) => {
      const type = resolve(member.type);
      const offset = roundUp(size, alignOf(type));
      size = offset + sizeOf(type);
      align = Math.max(align, alignOf(type));
      const start = part;
      // 末尾可以是长度不定的数组，它不能作为值取出来，也就没有后面的成员要编号
      if (type.k !== 'array' || type.count !== undefined) part += parts(type).length;
      return { name: member.name, type, offset, part: start };
    });
    return { k: 'struct', name, members, size: roundUp(size, align), align };
  }

  return resolve;
}

/** 类型参数里的类型也按表达式解析（wgslParser.ts），取回类型的写法 */
export function typeOf(expr: Expr): TypeName {
  if (expr.k === 'name') return { name: expr.name, args: [] };
  if (expr.k === 'call') return expr.callee;
  throw new Error('WGSL: expected a type');
}

export function elementType(type: Type): { el: Element } {
  if (type.k === 'scalar' || type.k === 'vector') return type;
  if (type.k === 'matrix') return { el: 'f32' };
  throw new Error(`WGSL: expected a scalar or vector, got a ${type.k}`);
}

/** 算好的值，按 parts(type) 拆成几个表达式。比较两个 f32 向量得到的布尔向量例外：只有一个 v128 掩码 */
export interface Value { type: Type; parts: Node[] }
export const isMask = ({ type, parts: [node] }: Value) => type.k === 'vector' && type.el === 'bool' && node.type === 'v128';

/** 字面量转成其他操作数的类型。全是字面量时 int 随 float */
export function unify(values: Value[]): Value[] {
  const kinds = values.filter(({ type }) => type.k === 'scalar' || type.k === 'vector').map(({ type }) => elementType(type).el);
  const known = kinds.find((el) => el !== 'int' && el !== 'float') ?? (kinds.includes('float') ? 'float' : 'int');
  return values.map((value) => {
    if (value.type.k !== 'scalar' || (value.type.el !== 'int' && value.type.el !== 'float')) return value;
    return { type: scalar(known), parts: [convert(value.parts[0], value.type.el, known)] };
  });
}
