/** WebAssembly 的中间表示与二进制编码，供 wgslCompiler.ts 使用。表达式是树，语句是列表，跳转用标签对象表示 */

/** v128 装三维、四维的 f32 向量，三维的第 4 个数没有意义 */
export type Wasm = 'i32' | 'f32' | 'v128';

export interface Local {
  type: Wasm;
  /** 会被多次赋值：引用它的表达式不能拖到下一次赋值之后再算 */
  mutable: boolean;
}

export type Node = { type: Wasm; volatile: boolean } & (
  | { op: 'const'; value: number }
  | { op: 'vector'; values: number[] }
  | { op: 'get'; local: Local }
  | { op: 'global'; index: number }
  | { op: 'load'; at: Node; offset: number }
  /** code：操作码，按 args 的次序取操作数 */
  | { op: 'apply'; code: number[]; args: Node[] }
  | { op: 'math'; name: MathImport; args: Node[] }
  | { op: 'if'; when: Node; then: Node; otherwise: Node }
);

export interface Label { kind: 'label' }

export type Code =
  | { op: 'set'; local: Local; value: Node }
  | { op: 'setGlobal'; index: number; value: Node }
  /** lanes 为 3 时只写向量的前三个数，第 4 个数的位置可能是别的成员 */
  | { op: 'store'; at: Node; offset: number; value: Node; lanes?: 3 }
  | { op: 'if'; when: Node; then: Code[]; otherwise: Code[] }
  | { op: 'block' | 'loop'; label: Label; body: Code[] }
  | { op: 'br'; label: Label; when?: Node }
  | { op: 'call'; callee: WasmFunction; args: Node[]; results: Local[] }
  /** 原子地读出旧值再写入，code：操作码 */
  | { op: 'atomic'; code: number; at: Node; offset: number; args: Node[]; old: Local };

export interface WasmFunction {
  name: string;
  exported: boolean;
  params: Local[];
  results: Local[];
  body: Code[];
}

/** 没有对应指令、从 JS 的 Math 引入的函数。只有扣子、抓取偶尔用到，不值得自己实现 */
const MATH = ['sin', 'exp'] as const;
export type MathImport = (typeof MATH)[number];

export const mathImports = Object.fromEntries(MATH.map((name) => [name, Math[name]]));

const TYPE = { i32: 0x7f, f32: 0x7d, v128: 0x7b } as const;

function unsigned(value: number): number[] {
  const out: number[] = [];
  do {
    const byte = value & 0x7f;
    value >>>= 7;
    out.push(value ? byte | 0x80 : byte);
  } while (value);
  return out;
}

function signed(value: number): number[] {
  const out: number[] = [];
  for (;;) {
    const byte = value & 0x7f;
    value >>= 7;
    if ((value === 0 && !(byte & 0x40)) || (value === -1 && byte & 0x40)) return [...out, byte];
    out.push(byte | 0x80);
  }
}

const float = new Float32Array(1);
const floatBytes = new Uint8Array(float.buffer);

const text = (value: string) => [...unsigned(value.length), ...Array.from(value, (c) => c.charCodeAt(0))];
const vector = (items: number[][]) => [...unsigned(items.length), ...items.flat()];

/** 逐个访问 node 与它的操作数 */
function visit(node: Node, each: (node: Node) => void): void {
  each(node);
  if (node.op === 'load') visit(node.at, each);
  else if (node.op === 'apply' || node.op === 'math') for (const arg of node.args) visit(arg, each);
  else if (node.op === 'if') for (const part of [node.when, node.then, node.otherwise]) visit(part, each);
}

function visitCode(body: Code[], each: (node: Node) => void): void {
  for (const code of body) {
    if (code.op === 'set' || code.op === 'setGlobal') visit(code.value, each);
    else if (code.op === 'store') [code.at, code.value].forEach((node) => visit(node, each));
    else if (code.op === 'call') code.args.forEach((node) => visit(node, each));
    else if (code.op === 'atomic') [code.at, ...code.args].forEach((node) => visit(node, each));
    else if (code.op === 'br') code.when && visit(code.when, each);
    else if (code.op === 'if') {
      visit(code.when, each);
      visitCode(code.then, each);
      visitCode(code.otherwise, each);
    } else visitCode(code.body, each);
  }
}

/** 去掉算了但没有用到的局部变量：结构体、向量整个求出来，常常只用其中几个分量。表达式都没有副作用，可以直接删 */
function prune(fn: WasmFunction): void {
  for (;;) {
    const used = new Set(fn.results);
    visitCode(fn.body, (node) => { if (node.op === 'get') used.add(node.local); });
    let removed = false;
    const keep = (body: Code[]): Code[] => body.filter((code) => {
      if (code.op === 'set' && !used.has(code.local)) {
        removed = true;
        return false;
      }
      if (code.op === 'if') {
        code.then = keep(code.then);
        code.otherwise = keep(code.otherwise);
      } else if (code.op === 'block' || code.op === 'loop') code.body = keep(code.body);
      return true;
    });
    fn.body = keep(fn.body);
    if (!removed) return;
  }
}

function encodeFunction(fn: WasmFunction, indexOf: (fn: WasmFunction) => number): number[] {
  const bytes: number[] = [];
  const locals = new Map<Local, number>(fn.params.map((local, i) => [local, i]));
  // 同类型的局部变量在声明里连续排列，先收集再编号
  const seen = new Set<Local>();
  const note = (local: Local) => { if (!locals.has(local)) seen.add(local); };
  fn.results.forEach(note);
  visitCode(fn.body, (node) => { if (node.op === 'get') note(node.local); });
  const collect = (body: Code[]): void => body.forEach((code) => {
    if (code.op === 'set') note(code.local);
    else if (code.op === 'atomic') note(code.old);
    else if (code.op === 'call') code.results.forEach(note);
    else if (code.op === 'if') [code.then, code.otherwise].forEach(collect);
    else if (code.op === 'block' || code.op === 'loop') collect(code.body);
  });
  collect(fn.body);
  const groups = (['i32', 'f32', 'v128'] as const).map((type) => ({ type, members: [...seen].filter((local) => local.type === type) })).filter(({ members }) => members.length);
  for (const { members } of groups) for (const local of members) locals.set(local, locals.size);

  const push = (...values: number[]) => { for (const v of values) bytes.push(v); };
  const indexed = (code: number, index: number) => push(code, ...unsigned(index));

  function node(n: Node): void {
    switch (n.op) {
      case 'const':
        if (n.type === 'i32') push(0x41, ...signed(n.value | 0));
        else {
          float[0] = n.value;
          push(0x43, ...floatBytes);
        }
        break;
      case 'vector':
        push(0xfd, 0x0c, ...new Uint8Array(Float32Array.from(n.values).buffer));
        break;
      case 'get': indexed(0x20, locals.get(n.local)!); break;
      case 'global': indexed(0x23, n.index); break;
      case 'load':
        node(n.at);
        push(...{ i32: [0x28], f32: [0x2a], v128: [0xfd, 0x00] }[n.type], 2, ...unsigned(n.offset));
        break;
      case 'apply':
        n.args.forEach(node);
        push(...n.code);
        break;
      case 'math':
        n.args.forEach(node);
        indexed(0x10, MATH.indexOf(n.name));
        break;
      case 'if':
        node(n.when);
        push(0x04, TYPE[n.type]);
        node(n.then);
        push(0x05);
        node(n.otherwise);
        push(0x0b);
    }
  }

  /** 由外到内的标签，if 占一层但没有标签 */
  const labels: (Label | null)[] = [];
  const nested = (label: Label | null, inner: () => void) => {
    labels.push(label);
    inner();
    labels.pop();
  };
  function statements(body: Code[]): void {
    for (const code of body) {
      switch (code.op) {
        case 'set':
          node(code.value);
          indexed(0x21, locals.get(code.local)!);
          break;
        case 'setGlobal':
          node(code.value);
          indexed(0x24, code.index);
          break;
        case 'store':
          node(code.at);
          node(code.value);
          if (code.lanes) {
            push(0xfd, 0x5b, 2, ...unsigned(code.offset), 0);
            node(code.at);
            node(code.value);
            push(0xfd, 0x5a, 2, ...unsigned(code.offset + 8), 2);
          } else push(...{ i32: [0x36], f32: [0x38], v128: [0xfd, 0x0b] }[code.value.type], 2, ...unsigned(code.offset));
          break;
        case 'if':
          node(code.when);
          push(0x04, 0x40);
          nested(null, () => {
            statements(code.then);
            if (code.otherwise.length) {
              push(0x05);
              statements(code.otherwise);
            }
          });
          push(0x0b);
          break;
        case 'block':
        case 'loop':
          push(code.op === 'block' ? 0x02 : 0x03, 0x40);
          nested(code.label, () => statements(code.body));
          push(0x0b);
          break;
        case 'br':
          if (code.when) node(code.when);
          indexed(code.when ? 0x0d : 0x0c, labels.length - 1 - labels.lastIndexOf(code.label));
          break;
        case 'call':
          code.args.forEach(node);
          indexed(0x10, indexOf(code.callee));
          // 多个返回值在栈上，最后一个在最上面
          for (const local of code.results.slice().reverse()) indexed(0x21, locals.get(local)!);
          break;
        case 'atomic':
          node(code.at);
          code.args.forEach(node);
          push(0xfe, code.code, 2, ...unsigned(code.offset));
          indexed(0x21, locals.get(code.old)!);
      }
    }
  }
  statements(fn.body);
  for (const local of fn.results) indexed(0x20, locals.get(local)!);
  push(0x0b);
  const declared = vector(groups.map(({ type, members }) => [...unsigned(members.length), TYPE[type]]));
  const size = declared.length + bytes.length;
  return [...unsigned(size), ...declared].concat(bytes);
}

/**
 * 模块引入内存 env.memory、地址 env.scratch（编号为 0 的全局变量）与 Math 的函数，导出 exported 的函数。
 * globals：另外还有几个可变的 i32 全局变量，编号从 1 起。sharedPages：内存由多个线程共用时的页数上限
 */
export function encodeModule(functions: WasmFunction[], globals: number, sharedPages?: number): Uint8Array<ArrayBuffer> {
  functions.forEach(prune);
  const types: string[] = [];
  const typeOf = (params: Wasm[], results: Wasm[]) => {
    const key = [0x60, ...vector(params.map((t) => [TYPE[t]])), ...vector(results.map((t) => [TYPE[t]]))].join();
    if (!types.includes(key)) types.push(key);
    return types.indexOf(key);
  };
  const math = MATH.map((name) => [...text('math'), ...text(name), 0, ...unsigned(typeOf(['f32'], ['f32']))]);
  const signatures = functions.map(({ params, results }) => unsigned(typeOf(params.map((p) => p.type), results.map((r) => r.type))));
  const index = new Map(functions.map((fn, i) => [fn, MATH.length + i]));
  const sections: [number, number[]][] = [
    [1, vector(types.map((key) => key.split(',').map(Number)))],
    [2, vector([
      ...math,
      [...text('env'), ...text('memory'), 2, ...(sharedPages ? [3, 1, ...unsigned(sharedPages)] : [0, 1])],
      [...text('env'), ...text('scratch'), 3, TYPE.i32, 0],
    ])],
    [3, vector(signatures)],
    [6, vector(Array.from({ length: globals }, () => [TYPE.i32, 1, 0x41, 0, 0x0b]))],
    [7, vector(functions.filter((fn) => fn.exported).map((fn) => [...text(fn.name), 0, ...unsigned(index.get(fn)!)]))],
  ];
  const chunks: ArrayLike<number>[] = [[0, 0x61, 0x73, 0x6d, 1, 0, 0, 0]];
  for (const [id, body] of sections) chunks.push([id, ...unsigned(body.length)], body);
  const bodies = functions.map((fn) => encodeFunction(fn, (callee) => index.get(callee)!));
  const count = unsigned(bodies.length);
  chunks.push([10, ...unsigned(bodies.reduce((sum, body) => sum + body.length, count.length))], count, ...bodies);
  const out = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
  let end = 0;
  for (const chunk of chunks) {
    out.set(chunk, end);
    end += chunk.length;
  }
  return out;
}
