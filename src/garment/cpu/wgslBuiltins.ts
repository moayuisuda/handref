import type { MathImport, Node } from './wasmModule';
import { apply, both, choose, either, float, int, isFloat, lane, operate, real, shuffle, test } from './wasmNodes';
import { elementType, isMask, packed, scalar, unify, vector, type Element, type Value } from './wgslTypes';

/** 编译时要用到的函数体上下文 */
export interface Emitter {
  /** 要用不止一次的表达式，存进局部变量 */
  reuse(node: Node): Node;
  /** 与 n 维向量逐个分量运算时的各部分，标量重复使用 */
  spread(value: Value, n: number): Node[];
}

/** WGSL 的内置函数 */
export function builtin(name: string, given: Value[], emitter: Emitter): Value {
  const reuse = (node: Node) => emitter.reuse(node);
  const args = unify(given);
  const { el } = elementType(args[0].type);
  const n = Math.max(...args.map(({ type }) => (type.k === 'vector' ? type.n : 1)));
  const type = n === 1 ? scalar(el) : vector(n, el);
  /** 逐个分量计算，v128 一次算完 */
  const each = (run: (...nodes: Node[]) => Node): Value => {
    const all = args.map((arg) => emitter.spread(arg, n));
    return { type, parts: all[0].map((_, i) => run(...all.map((nodes) => nodes[i]))) };
  };
  const add = (a: Node, b: Node) => operate('+', 'f32', a, b);
  const sub = (a: Node, b: Node) => operate('-', 'f32', a, b);
  const mul = (a: Node, b: Node) => operate('*', 'f32', a, b);
  /** 各分量之和。v128 里取前 n 个 */
  const sum = (nodes: Node[]) => {
    if (nodes[0].type !== 'v128') return nodes.reduce(add);
    const all = reuse(nodes[0]);
    return Array.from({ length: n }, (_, i) => lane(all, i)).reduce(add);
  };
  const norm = (nodes: Node[]) => {
    const kept = nodes.map(reuse);
    return n === 1 ? float('abs', kept[0]) : float('sqrt', sum(kept.map((node) => mul(node, node))));
  };
  const extreme = (which: 'min' | 'max') => (a: Node, b: Node): Node => {
    if (isFloat(el)) return float(which, a, b);
    const x = reuse(a), y = reuse(b);
    return choose(operate(which === 'min' ? '<' : '>', el, x, y), x, y);
  };
  const least = extreme('min'), most = extreme('max');
  const one = (node: Node, as: Element = el): Value => ({ type: scalar(as), parts: [node] });
  const [a, b] = args.map((arg) => arg.parts);

  switch (name) {
    case 'min': return each(least);
    case 'max': return each(most);
    case 'clamp': return each((x, low, high) => least(most(x, low), high));
    case 'abs': return each((x) => {
      if (isFloat(el)) return float('abs', x);
      const kept = reuse(x);
      return choose(operate('<', 'i32', kept, int(0)), operate('-', 'i32', int(0), kept), kept);
    });
    case 'sign': return each((x) => {
      const kept = reuse(x), at = (v: number) => (isFloat(el) ? real(v) : int(v));
      return choose(operate('>', el, kept, at(0)), at(1), choose(operate('<', el, kept, at(0)), at(-1), at(0)));
    });
    case 'floor':
    case 'ceil':
    case 'round':
    case 'sqrt': return each((x) => float(name, x));
    case 'sin':
    case 'exp': return each((x) => {
      if (x.type !== 'f32') throw new Error(`WGSL: ${name} is only supported for scalars`);
      return { op: 'math', type: 'f32', name: name as MathImport, args: [x], volatile: x.volatile };
    });
    case 'mix': return each((x, y, t) => {
      const share = reuse(t);
      return add(mul(x, sub(real(1), share)), mul(y, share));
    });
    case 'smoothstep': return each((low, high, x) => {
      const from = reuse(low);
      const t = reuse(float('min', float('max', operate('/', 'f32', sub(x, from), sub(high, from)), real(0)), real(1)));
      return mul(mul(t, t), sub(real(3), mul(real(2), t)));
    });
    case 'dot': return one(sum(a.map((node, i) => mul(node, b[i]))));
    case 'length': return one(norm(a));
    case 'distance': return one(norm(a.map((node, i) => sub(node, b[i]))));
    case 'normalize': {
      const kept = a.map(reuse);
      const by = reuse(norm(kept));
      return { type, parts: kept.map((node) => operate('/', 'f32', node, by)) };
    }
    case 'cross': {
      const x = reuse(a[0]), y = reuse(b[0]);
      const turn = (node: Node) => shuffle(node, [1, 2, 0]);
      return { type, parts: [turn(reuse(sub(mul(x, turn(y)), mul(turn(x), y))))] };
    }
    case 'any': return one(isMask(args[0]) ? test(a[0], n, false) : a.reduce(either), 'bool');
    case 'all': return one(isMask(args[0]) ? test(a[0], n, true) : a.reduce(both), 'bool');
    case 'select': {
      // 条件是布尔，不参与前两项的类型统一
      const [no, yes] = unify(given.slice(0, 2)), [, , when] = given;
      const { el: kind } = elementType(no.type);
      const result = n === 1 ? scalar(kind) : vector(n, kind);
      const x = emitter.spread(no, n), y = emitter.spread(yes, n);
      if (when.type.k === 'scalar') {
        const which = reuse(when.parts[0]);
        return { type: result, parts: x.map((node, i) => choose(which, y[i], node)) };
      }
      if (packed(result) !== isMask(when)) throw new Error('WGSL: select needs a condition compared from vectors of the same kind');
      return { type: result, parts: x.map((node, i) => choose(when.parts[i], y[i], node)) };
    }
    case 'firstTrailingBit': return each((x) => apply('i32', [0x68], x));
    default: throw new Error(`WGSL: ${name} is not supported`);
  }
}
