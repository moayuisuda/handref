import { encodeModule, type Code, type Label, type Local, type Node, type Wasm, type WasmFunction } from './wasmModule';
import { both, choose, compose, constant, convert, either, get, int, isComparison, isConst, lane, load, negate, not, operate, real, reinterpret, shuffle, splat, wasmOf, withLane } from './wasmNodes';
import { builtin, type Emitter } from './wgslBuiltins';
import { parseWgsl, type Expr, type FunctionDecl, type Module, type Stmt } from './wgslParser';
import { elementType, packed, parts, scalar, sizeOf, strideOf, typeOf, typeResolver, unify, vector, type Element, type Type, type Value } from './wgslTypes';
import polyfill from './polyfill.wgsl?raw';

/**
 * 把布料的计算着色器（shaders/*.wgsl）编译成 WebAssembly，没有 WebGPU 的设备由 CPU 运行同一份程序（cpuDevice.ts）。
 *   - 每个计算入口成为一个导出函数，依次执行一段工作组里的全部线程。各段可以分给几个 CPU 线程同时执行（jobs.ts）：
 *     着色器的结果本来就与线程的先后无关（定点累加、互不共用顶点的分组）。
 *   - 结构体、矩阵、数组拆开放进局部变量，三维、四维的 f32 向量各占一个 v128，由浏览器的 WebAssembly 编译器分配寄存器。
 *   - 小函数、只调用一次的函数在调用处展开；次数固定的小循环逐次展开，按循环变量取分量就成了取固定的分量。
 */

/** 一次性展开的函数体、循环体的大小上限（语法树的节点数） */
const INLINE = 260;
const UNROLL = 400;
const UNROLL_TIMES = 9;

/** 内存里的值，用到哪个分量才读哪个。constant：一次派发期间不变 */
interface Ref { type: Type; at: Node; offset: number; constant: boolean }
/** 可变的局部变量或它的一部分。lane：只是 v128 里的一个分量 */
interface Variable { type: Type; locals: Local[]; lane?: number }
type Operand = Value | Ref;
type Binding = Operand | Variable;

const isRef = (some: Binding): some is Ref => 'at' in some;
const isVariable = (some: Binding): some is Variable => 'locals' in some;

/** 类型的一部分放在哪种局部变量里 */
const wasmType = ({ el, lanes }: { el: Element; lanes: number }): Wasm => (lanes > 1 ? 'v128' : wasmOf(el));

/** 函数体、表达式的大小，决定要不要展开 */
function weigh(some: unknown): number {
  if (Array.isArray(some)) return some.reduce((sum: number, item) => sum + weigh(item), 0);
  if (typeof some !== 'object' || some === null) return 0;
  return 1 + weigh(Object.values(some));
}
/** 语法树里的每个对象 */
function walk(some: unknown, each: (node: Expr | Stmt) => void): void {
  if (Array.isArray(some)) some.forEach((item) => walk(item, each));
  else if (typeof some === 'object' && some !== null) {
    if ('k' in some) each(some as Expr | Stmt);
    walk(Object.values(some), each);
  }
}
const assigns = (body: Stmt[], name: string) => {
  let found = false;
  walk(body, (node) => {
    if (node.k !== 'assign') return;
    let to = node.to;
    while (to.k === 'member' || to.k === 'index') to = to.of;
    found ||= to.k === 'name' && to.name === name;
  });
  return found;
};

interface Compiled { fn: WasmFunction; bindings: Set<number> }

export interface ShaderProgram {
  bytes: Uint8Array<ArrayBuffer>;
  /** 各计算入口用到的绑定编号。导出函数的参数见 jobs.ts 的 Program，每个绑定依次为地址、字节数 */
  entries: Map<string, number[]>;
  /** var<private> 占的字节数，每个线程各要一份 */
  scratch: number;
}

/** sharedPages：内存由多个线程共用时的页数上限 */
export function compileWgsl(code: string, sharedPages?: number): ShaderProgram {
  const module = parseWgsl(code);
  const library = parseWgsl(polyfill);
  for (const [name, fn] of library.functions) if (!module.functions.has(name)) module.functions.set(name, fn);
  return new ShaderCompiler(module).compile(sharedPages);
}

class ShaderCompiler {
  readonly resolve: (name: { name: string; args: Expr[] }) => Type;
  private readonly weights = new Map<string, number>();
  private readonly calls = new Map<string, number>();
  private readonly helpers = new Map<string, Compiled>();
  private readonly globals = new Map<string, Binding>();
  /** 编号最大的绑定加一；不展开的函数从全局变量取缓冲的地址，每个绑定占两个：地址、字节数 */
  private readonly bindingCount: number;
  private scratch = 0;

  constructor(readonly module: Module) {
    this.resolve = typeResolver(module, (expr) => {
      const [node] = new FunctionCompiler(this, true).evaluate(expr).parts;
      if (node.op !== 'const') throw new Error('WGSL: array length must be constant');
      return node.value;
    });
    this.bindingCount = Math.max(-1, ...Array.from(module.variables.values(), ({ binding }) => binding ?? -1)) + 1;
    for (const { body } of module.functions.values()) {
      walk(body, (node) => {
        if (node.k === 'call' && 'callee' in node) this.calls.set(node.callee.name, (this.calls.get(node.callee.name) ?? 0) + 1);
      });
    }
  }

  compile(sharedPages?: number): ShaderProgram {
    const entries: ShaderProgram['entries'] = new Map();
    const functions: WasmFunction[] = [];
    for (const declared of this.module.functions.values()) {
      if (!declared.workgroup) continue;
      const compiler = new FunctionCompiler(this, true);
      const [workgroup] = compiler.evaluate(declared.workgroup).parts;
      const { fn, bindings } = compiler.entry(declared, workgroup);
      functions.push(fn);
      entries.set(declared.name, bindings);
    }
    functions.push(...Array.from(this.helpers.values(), ({ fn }) => fn));
    return { bytes: encodeModule(functions, 2 * this.bindingCount, sharedPages), entries, scratch: this.scratch };
  }

  /** 展开后的大小，含它调用的函数 */
  private weight(name: string): number {
    const known = this.weights.get(name);
    if (known !== undefined) return known;
    const { body } = this.module.functions.get(name)!;
    let total = weigh(body);
    walk(body, (node) => {
      if (node.k === 'call' && 'callee' in node && this.module.functions.has(node.callee.name)) total += this.weight(node.callee.name);
    });
    this.weights.set(name, total);
    return total;
  }

  inlines(name: string): boolean {
    return this.calls.get(name) === 1 || this.weight(name) <= INLINE;
  }

  /** 单独成为一个 WebAssembly 函数的着色器函数 */
  helper(name: string): Compiled {
    const known = this.helpers.get(name);
    if (known) return known;
    const compiled = new FunctionCompiler(this, false).helper(this.module.functions.get(name)!);
    this.helpers.set(name, compiled);
    return compiled;
  }

  /** 模块级的常量与 var<private>。缓冲随函数不同，由 FunctionCompiler 处理 */
  global(name: string): Binding | undefined {
    const known = this.globals.get(name);
    if (known) return known;
    let binding: Binding | undefined;
    const declared = this.module.consts.get(name), variable = this.module.variables.get(name);
    if (declared) binding = new FunctionCompiler(this, true).declared(declared.value, declared.type && this.resolve(declared.type));
    else if (variable?.space === 'private') {
      const type = this.resolve(variable.type);
      binding = { type, at: { op: 'global', type: 'i32', index: 0, volatile: false }, offset: this.scratch, constant: false };
      this.scratch += Math.ceil(sizeOf(type) / 16) * 16;
    }
    if (binding) this.globals.set(name, binding);
    return binding;
  }
}

type Scope = Map<string, Binding>;

/** 编译一个 WebAssembly 函数：着色器语句依次翻译进 out */
class FunctionCompiler implements Emitter {
  private out: Code[] = [];
  private scopes: Scope[] = [new Map()];
  private breaks: Label[] = [];
  private continues: Label[] = [];
  /** 展开的各层函数：返回值写到哪里，之后跳到哪里 */
  private returns: { label: Label; results: Local[]; type?: Type; jumped: boolean }[] = [];
  /** 入口函数：各绑定的地址、字节数（参数），与派发前读好的 uniform */
  private readonly bases = new Map<number, [Local, Local]>();
  private readonly uniforms = new Map<string, { local: Local; at: Node; offset: number }>();
  /** 用到的绑定，含它调用的函数用到的 */
  private readonly bindings = new Set<number>();
  /** 其中由调用的函数用到、要写进全局变量的 */
  private readonly shared = new Set<number>();

  constructor(private readonly shader: ShaderCompiler, private readonly isEntry: boolean) {}

  // —— 函数 ——

  entry(declared: FunctionDecl, workgroup: Node): { fn: WasmFunction; bindings: number[] } {
    const [first, last, groups] = Array.from({ length: 3 }, (): Local => ({ type: 'i32', mutable: false }));
    const thread: Local = { type: 'i32', mutable: true };
    const scope: Scope = new Map();
    for (const { name, builtin } of declared.params) {
      const x = builtin === 'num_workgroups' ? get(groups) : get(thread);
      // 只有一维派发，y、z 固定
      scope.set(name, { type: vector(3, 'u32'), parts: [x, ...(builtin === 'num_workgroups' ? [int(1), int(1)] : [int(0), int(0)])] });
    }
    const top: Label = { kind: 'label' };
    const body = this.capture(() => this.inline(declared, scope));
    const end = this.temporary(operate('*', 'u32', get(last), workgroup));
    const loop: Code = {
      op: 'loop', label: top, body: [
        ...body,
        { op: 'set', local: thread, value: operate('+', 'u32', get(thread), int(1)) },
        { op: 'br', label: top, when: operate('<', 'u32', get(thread), end) },
      ],
    };
    const bindings = [...this.bindings].sort((a, b) => a - b);
    const prologue: Code[] = [
      ...[...this.shared].flatMap((binding): Code[] => this.base(binding).map((local, i) => ({ op: 'setGlobal', index: 1 + 2 * binding + i, value: get(local) }))),
      ...Array.from(this.uniforms.values(), ({ local, at, offset }): Code => ({ op: 'set', local, value: load(local.type, at, offset) })),
    ];
    const fn: WasmFunction = {
      name: declared.name, exported: true, results: [],
      params: [first, last, groups, ...bindings.flatMap((binding) => this.base(binding))],
      // 每段至少有一个工作组
      body: [...prologue, { op: 'set', local: thread, value: operate('*', 'u32', get(first), workgroup) }, ...this.out, loop],
    };
    return { fn, bindings };
  }

  helper(declared: FunctionDecl): Compiled {
    const params: Local[] = [];
    const scope: Scope = new Map(declared.params.map(({ name, type: written }) => {
      const type = this.shader.resolve(written);
      const locals = parts(type).map((part): Local => ({ type: wasmType(part), mutable: false }));
      params.push(...locals);
      return [name, { type, parts: locals.map(get) }];
    }));
    const result = this.inline(declared, scope);
    const results = result ? result.parts.map((node): Local => {
      const local: Local = { type: node.type, mutable: false };
      this.out.push({ op: 'set', local, value: node });
      return local;
    }) : [];
    return { fn: { name: declared.name, exported: false, params, results, body: this.out }, bindings: this.bindings };
  }

  private base(binding: number): [Local, Local] {
    let locals = this.bases.get(binding);
    if (!locals) this.bases.set(binding, locals = [{ type: 'i32', mutable: false }, { type: 'i32', mutable: false }]);
    return locals;
  }

  /** 缓冲的地址（which 为 0）或字节数（1） */
  private bufferAt(binding: number, which: 0 | 1): Node {
    this.bindings.add(binding);
    return this.isEntry ? get(this.base(binding)[which]) : { op: 'global', type: 'i32', index: 1 + 2 * binding + which, volatile: false };
  }

  /** 在当前位置展开函数体 */
  private inline(fn: FunctionDecl, scope: Scope): Value | undefined {
    const type = fn.result && this.shader.resolve(fn.result);
    const outer = { scopes: this.scopes, breaks: this.breaks, continues: this.continues };
    this.scopes = [scope];
    this.breaks = [];
    this.continues = [];
    let result: Value | undefined;
    const [only] = fn.body;
    if (fn.body.length === 1 && only.k === 'return' && only.value) result = this.coerce(this.evaluate(only.value), type!);
    else {
      const frame = {
        label: { kind: 'label' } as Label, type, jumped: false,
        results: type ? parts(type).map((part): Local => ({ type: wasmType(part), mutable: true })) : [],
      };
      this.returns.push(frame);
      const body = this.capture(() => this.statements(fn.body, true));
      this.returns.pop();
      if (frame.jumped) this.out.push({ op: 'block', label: frame.label, body });
      else for (const code of body) this.out.push(code);
      if (type) result = { type, parts: frame.results.map(get) };
    }
    Object.assign(this, outer);
    return result;
  }

  // —— 语句 ——

  private capture(run: () => void): Code[] {
    const outer = this.out;
    this.out = [];
    run();
    const captured = this.out;
    this.out = outer;
    return captured;
  }

  /** tail：之后函数就结束，return 不必跳转。返回这些语句之后是否还会往下执行 */
  private statements(body: Stmt[], tail = false): boolean {
    this.scopes.push(new Map());
    let reachable = true;
    for (let i = 0; i < body.length && reachable; i++) reachable = this.statement(body[i], tail && i === body.length - 1);
    this.scopes.pop();
    return reachable;
  }

  private statement(stmt: Stmt, tail: boolean): boolean {
    switch (stmt.k) {
      case 'declare': {
        const type = stmt.type && this.shader.resolve(stmt.type);
        const value = this.declared(stmt.value, type);
        this.scopes.at(-1)!.set(stmt.name, stmt.mutable ? this.variable(value) : value);
        return true;
      }
      case 'assign':
        this.assign(stmt.to, stmt.op, stmt.value);
        return true;
      case 'call':
        this.operand(stmt.call);
        return true;
      case 'block': return this.statements(stmt.body, tail);
      case 'if': {
        const [when] = this.evaluate(stmt.when).parts;
        if (when.op === 'const') return this.statements(when.value ? stmt.then : stmt.otherwise, tail);
        let after = false;
        const then = this.capture(() => { after = this.statements(stmt.then, tail) || after; });
        const otherwise = this.capture(() => { after = this.statements(stmt.otherwise, tail) || after; });
        this.out.push({ op: 'if', when, then, otherwise });
        return after;
      }
      case 'for':
        this.loop(stmt);
        return true;
      case 'break':
        this.out.push({ op: 'br', label: this.breaks.at(-1)! });
        return false;
      case 'continue':
        this.out.push({ op: 'br', label: this.continues.at(-1)! });
        return false;
      case 'return': {
        const frame = this.returns.at(-1)!;
        if (stmt.value) this.write(frame.results, this.coerce(this.evaluate(stmt.value), frame.type!).parts);
        if (!tail) {
          frame.jumped = true;
          this.out.push({ op: 'br', label: frame.label });
        }
        return false;
      }
    }
  }

  private loop({ init, when, update, body }: Extract<Stmt, { k: 'for' }>): void {
    const done: Label = { kind: 'label' };
    this.breaks.push(done);
    this.scopes.push(new Map());
    const times = this.unrolled(init, when, update, body);
    const run = (): Code => {
      const next: Label = { kind: 'label' };
      this.continues.push(next);
      const inner = this.capture(() => this.statements(body));
      this.continues.pop();
      return { op: 'block', label: next, body: inner };
    };
    const whole = this.capture(() => {
      if (times) {
        for (const value of times.values) {
          this.scopes.at(-1)!.set(times.name, value);
          this.out.push(run());
        }
        return;
      }
      if (init) this.statement(init, false);
      const top: Label = { kind: 'label' };
      const inner = this.capture(() => {
        if (when) this.out.push({ op: 'br', label: done, when: not(this.evaluate(when).parts[0]) });
        this.out.push(run());
        if (update) this.statement(update, false);
        this.out.push({ op: 'br', label: top });
      });
      this.out.push({ op: 'loop', label: top, body: inner });
    });
    this.out.push({ op: 'block', label: done, body: whole });
    this.scopes.pop();
    this.breaks.pop();
  }

  /** 次数固定的小循环：循环变量依次取的值。不适合展开时返回 null */
  private unrolled(init: Stmt | undefined, when: Expr | undefined, update: Stmt | undefined, body: Stmt[]): { name: string; values: Value[] } | null {
    if (init?.k !== 'declare' || !when || update?.k !== 'assign' || update.to.k !== 'name' || update.to.name !== init.name || assigns(body, init.name)) return null;
    const { name } = init, scope = this.scopes.at(-1)!;
    const values: Value[] = [];
    let known = true;
    // 只为求出次数，生成的语句不要
    this.capture(() => {
      let value = this.declared(init.value, init.type && this.shader.resolve(init.type));
      for (;;) {
        scope.set(name, value);
        const [go] = this.evaluate(when).parts;
        known = value.parts[0].op === 'const' && go.op === 'const' && values.length <= UNROLL_TIMES;
        if (!known || isConst(go, 0)) return;
        values.push(value);
        value = this.coerce(this.evaluate({ k: 'binary', op: update.op, a: update.to, b: update.value }), value.type);
      }
    });
    scope.delete(name);
    return known && values.length <= UNROLL_TIMES && values.length * weigh(body) <= UNROLL ? { name, values } : null;
  }

  /** 声明的初值：没写时为零 */
  declared(value: Expr | undefined, type: Type | undefined): Value {
    if (!value) return this.zero(type!);
    const given = this.evaluate(value);
    const el = given.type.k === 'scalar' ? given.type.el : null;
    // const 里没写类型的数保持字面量的灵活，局部变量在 variable 里定下来
    const typed = type ? this.coerce(given, type) : given;
    return el === null && !type ? this.settle(given) : this.settle(typed);
  }

  private variable({ type, parts: nodes }: Value): Variable {
    const settled = type.k === 'scalar' && (type.el === 'int' || type.el === 'float') ? scalar(type.el === 'int' ? 'i32' : 'f32') : type;
    const locals = nodes.map((node): Local => ({ type: node.type, mutable: true }));
    this.write(locals, nodes);
    return { type: settled, locals };
  }

  /** 全部算出来再写，右侧可能用到左侧的旧值 */
  private write(locals: Local[], nodes: Node[]): void {
    const ready = locals.length > 1 ? nodes.map((node) => (node.volatile ? this.temporary(node) : node)) : nodes;
    locals.forEach((local, i) => this.out.push({ op: 'set', local, value: ready[i] }));
  }

  private assign(target: Expr, op: string, value: Expr): void {
    const dynamic = target.k === 'index' ? this.variableElement(target) : null;
    const [right] = this.sequence([() => this.evaluate(value)]);
    const to = dynamic ? dynamic.to : this.place(target);
    const current = (): Value => (dynamic ? this.pick(dynamic.to, dynamic.at) : this.read(to));
    const next = this.coerce(op ? this.combine(op, current(), right as Value) : right as Value, dynamic ? elementOf(dynamic.to.type) : to.type);
    if (dynamic) {
      // 按变量取局部变量的分量：没有地址，逐个判断是不是这一个
      const { type, locals } = dynamic.to, each = next.parts.length;
      const nodes = next.parts.map((node) => this.reuse(node));
      const all = this.pieces(this.read(dynamic.to)).map((old, i) => choose(operate('==', 'i32', dynamic.at, int(Math.floor(i / each))), nodes[i % each], old));
      this.write(locals, packed(type) ? [compose(all)] : all);
    } else if (isVariable(to)) {
      const { locals, lane: at } = to;
      this.write(locals, at === undefined ? next.parts : [withLane(get(locals[0]), at, next.parts[0])]);
    }
    else if (isRef(to)) this.store(to, next.parts);
    else throw new Error('WGSL: cannot assign to a value');
  }

  private store(to: Ref, nodes: Node[]): void {
    const at = this.reuse(to.at);
    const ready = nodes.length > 1 ? nodes.map((node) => (node.volatile ? this.temporary(node) : node)) : nodes;
    parts(to.type).forEach(({ offset, lanes }, i) => {
      const place = { op: 'store', at, offset: to.offset + offset } as const;
      this.out.push(lanes === 3 ? { ...place, value: this.reuse(ready[i]), lanes } : { ...place, value: ready[i] });
    });
  }

  /** 下标不是常量的局部变量分量，如 corner[k] */
  private variableElement({ of, at }: Extract<Expr, { k: 'index' }>): { to: Variable; at: Node } | null {
    const to = this.place(of);
    if (!isVariable(to)) return null;
    const index = this.reuse(this.evaluate(at).parts[0]);
    return index.op === 'const' ? null : { to, at: index };
  }

  // —— 取值 ——

  private lookup(name: string): Binding | undefined {
    for (let i = this.scopes.length - 1; i >= 0; i--) {
      const found = this.scopes[i].get(name);
      if (found) return found;
    }
    const variable = this.shader.module.variables.get(name);
    if (variable?.binding !== undefined) {
      return { type: this.shader.resolve(variable.type), at: this.bufferAt(variable.binding, 0), offset: 0, constant: variable.space === 'uniform' };
    }
    return this.shader.global(name);
  }

  /** 表达式所在的位置：局部变量或内存。两者都不是时返回算好的值 */
  private place(expr: Expr): Binding {
    if (expr.k === 'name') {
      const found = this.lookup(expr.name);
      if (!found) throw new Error(`WGSL: unknown name ${expr.name}`);
      return found;
    }
    if (expr.k === 'member') return this.member(this.place(expr.of), expr.name);
    if (expr.k === 'index') return this.element(expr);
    return this.evaluate(expr);
  }

  private member(of: Binding, name: string): Binding {
    const { type } = of;
    if (type.k === 'struct') {
      const member = type.members.find((m) => m.name === name);
      if (!member) throw new Error(`WGSL: ${type.name} has no member ${name}`);
      if (isRef(of)) return { ...of, type: member.type, offset: of.offset + member.offset };
      return slice(of, member.type, member.part);
    }
    if (type.k !== 'vector') throw new Error(`WGSL: .${name} on a ${type.k}`);
    const picked = Array.from(name, (c) => Math.max('xyzw'.indexOf(c), 'rgba'.indexOf(c)));
    const result = picked.length === 1 ? scalar(type.el) : vector(picked.length, type.el);
    const consecutive = picked.every((p, i) => p === picked[0] + i);
    // 整个读出的向量一次读 16 字节，从中间开始会越过末尾，所以只在从头取时直接读
    if (isRef(of) && consecutive && (!packed(result) || picked[0] === 0)) return { ...of, type: result, offset: of.offset + 4 * picked[0] };
    if (isVariable(of) && picked.length === 1) return this.component(of, picked[0]);
    const all = this.read(of);
    if (packed(type) && packed(result)) return { type: result, parts: [consecutive && picked[0] === 0 ? all.parts[0] : shuffle(all.parts[0], picked)] };
    const each = this.pieces(all);
    const nodes = picked.map((p) => each[p]);
    return { type: result, parts: packed(result) ? [compose(nodes)] : nodes };
  }

  /** 向量的一个分量 */
  private component(of: Value | Variable, i: number): Value | Variable {
    const type = elementOf(of.type);
    if (!packed(of.type)) return slice(of, type, i);
    return isVariable(of) ? { type, locals: of.locals, lane: i } : { type, parts: [lane(of.parts[0], i)] };
  }

  /** 拆成能单独选取的各部分：v128 拆成标量，其余的与 parts 相同 */
  private pieces({ type, parts: nodes }: Value): Node[] {
    if (type.k !== 'vector' || !packed(type)) return nodes;
    const whole = this.reuse(nodes[0]);
    return Array.from({ length: type.n }, (_, i) => lane(whole, i));
  }

  private element({ of, at }: Extract<Expr, { k: 'index' }>): Binding {
    const [whole, index] = this.sequence([() => this.place(of), () => this.evaluate(at)]) as [Binding, Value];
    const type = elementOf(whole.type);
    const [i] = index.parts;
    if (isRef(whole)) {
      const stride = whole.type.k === 'vector' ? 4 : whole.type.k === 'matrix' ? 16 : strideOf(type);
      if (i.op === 'const') return { ...whole, type, offset: whole.offset + stride * i.value };
      return { ...whole, type, at: operate('+', 'i32', whole.at, scale(i, stride)) };
    }
    if (i.op === 'const') return whole.type.k === 'vector' ? this.component(whole, i.value) : slice(whole, type, i.value * parts(type).length);
    return this.pick(whole, this.reuse(i));
  }

  /** 按变量取局部变量、算好的值的分量 */
  private pick(whole: Value | Variable, at: Node): Value {
    const type = elementOf(whole.type);
    const all = this.pieces(this.read(whole)), each = parts(type).length;
    return {
      type,
      parts: Array.from({ length: each }, (_, p) => {
        let out = all[all.length - each + p];
        for (let i = all.length / each - 2; i >= 0; i--) out = choose(operate('==', 'i32', at, int(i)), all[i * each + p], out);
        return out;
      }),
    };
  }

  private read(some: Binding): Value {
    if (isVariable(some)) {
      const { type, locals, lane: at } = some;
      return { type, parts: at === undefined ? locals.map(get) : [lane(get(locals[0]), at)] };
    }
    if (!isRef(some)) return some;
    const layout = parts(some.type);
    if (some.constant && this.isEntry && some.at.op === 'get') {
      const base = some.at.local;
      return { type: some.type, parts: layout.map((part) => this.uniform(base, some.at, wasmType(part), some.offset + part.offset)) };
    }
    const at = layout.length > 1 ? this.reuse(some.at) : some.at;
    return { type: some.type, parts: layout.map((part) => load(wasmType(part), at, some.offset + part.offset)) };
  }

  /** uniform 在一次派发里不变，进入函数时读一次，不必每个线程都读 */
  private uniform(base: Local, at: Node, type: Wasm, offset: number): Node {
    const binding = [...this.bases].find(([, [address]]) => address === base)![0];
    const key = `${binding}:${offset}:${type}`;
    let known = this.uniforms.get(key);
    if (!known) this.uniforms.set(key, known = { local: { type, mutable: false }, at, offset });
    return get(known.local);
  }

  /** 存进新的局部变量，之后引用它不再重复计算 */
  private temporary(node: Node): Node {
    const local: Local = { type: node.type, mutable: false };
    this.out.push({ op: 'set', local, value: node });
    return get(local);
  }

  /** 要用不止一次的表达式 */
  reuse(node: Node): Node {
    return node.op === 'const' || node.op === 'vector' || node.op === 'global' || node.op === 'get' ? node : this.temporary(node);
  }

  private settle(value: Value): Value {
    return { type: value.type, parts: value.parts.map((node) => (node.volatile ? this.temporary(node) : this.reuse(node))) };
  }

  /** 依次求各操作数。后面的操作数生成了语句（调用的函数可能改写内存），前面还没算的先算出来 */
  private sequence<T extends Binding>(evaluate: (() => T)[]): T[] {
    const done: T[] = [];
    for (const run of evaluate) {
      let value!: T;
      const emitted = this.capture(() => { value = run(); });
      if (emitted.length) {
        done.forEach((earlier, i) => {
          if (isVariable(earlier)) return;
          if (isRef(earlier)) done[i] = { ...earlier, at: this.reuse(earlier.at) };
          else if (earlier.parts.some((node) => node.volatile)) done[i] = { ...earlier, parts: earlier.parts.map((node) => (node.volatile ? this.temporary(node) : node)) };
        });
        for (const code of emitted) this.out.push(code);
      }
      done.push(value);
    }
    return done;
  }

  evaluate(expr: Expr): Value {
    return this.read(this.operand(expr));
  }

  private operand(expr: Expr): Binding {
    switch (expr.k) {
      case 'num': return { type: scalar(expr.kind), parts: [constant(wasmOf(expr.kind), expr.value)] };
      case 'bool': return { type: scalar('bool'), parts: [int(Number(expr.value))] };
      case 'unary': return this.unary(expr.op, expr.of);
      case 'binary': return this.binary(expr);
      case 'call': return this.call(expr);
      default: return this.place(expr);
    }
  }

  private unary(op: string, of: Expr): Value {
    const value = this.evaluate(of);
    const { el } = elementType(value.type);
    const run = (node: Node): Node => {
      if (op === '!') return not(node);
      if (op === '~') return operate('^', el, node, int(-1));
      return negate(node, el);
    };
    return { type: value.type, parts: value.parts.map(run) };
  }

  private binary({ op, a, b }: Extract<Expr, { k: 'binary' }>): Value {
    if (op === '&&' || op === '||') {
      const [left] = this.evaluate(a).parts;
      if (left.op === 'const') return op === '&&' === !!left.value ? this.evaluate(b) : { type: scalar('bool'), parts: [left] };
      let right!: Node;
      const emitted = this.capture(() => { [right] = this.evaluate(b).parts; });
      if (!emitted.length) return { type: scalar('bool'), parts: [op === '&&' ? both(left, right) : either(left, right)] };
      // 右侧含函数调用：左侧已经定了结果时不执行
      const result: Local = { type: 'i32', mutable: true };
      this.out.push({ op: 'set', local: result, value: left });
      emitted.push({ op: 'set', local: result, value: right });
      this.out.push({ op: 'if', when: op === '&&' ? get(result) : not(get(result)), then: emitted, otherwise: [] });
      return { type: scalar('bool'), parts: [get(result)] };
    }
    const [left, right] = this.sequence([() => this.evaluate(a), () => this.evaluate(b)]);
    return this.combine(op, left, right);
  }

  private combine(op: string, a: Value, b: Value): Value {
    if (a.type.k === 'matrix' || b.type.k === 'matrix') {
      if (op !== '*' || a.type.k !== 'matrix' || b.type.k !== 'vector') throw new Error('WGSL: only matrix * vector is supported');
      const v = this.pieces(b);
      return { type: b.type, parts: [a.parts.map((column, c) => operate('*', 'f32', column, v[c])).reduce((x, y) => operate('+', 'f32', x, y))] };
    }
    // 移位的右侧总是 u32，不参与统一类型
    const [left, right] = op === '<<' || op === '>>' ? [a, b] : unify([a, b]);
    const { el } = elementType(left.type);
    const n = Math.max(...[left, right].map(({ type }) => (type.k === 'vector' ? type.n : 1)));
    const x = this.spread(left, n), y = this.spread(right, n);
    const type = isComparison(op) ? 'bool' : el;
    return { type: n === 1 ? scalar(type) : vector(n, type), parts: x.map((node, i) => operate(op, el, node, y[i])) };
  }

  /** 与 n 维向量逐个分量运算时的各部分，标量重复使用 */
  spread(value: Value, n: number): Node[] {
    if (n === 1 || value.type.k === 'vector') return value.parts;
    if (packed(vector(n, elementType(value.type).el))) return [splat(value.parts[0])];
    const node = this.reuse(value.parts[0]);
    return Array.from({ length: n }, () => node);
  }

  private zero(type: Type): Value {
    return { type, parts: parts(type).map((part) => (part.lanes > 1 ? splat(real(0)) : constant(wasmOf(part.el), 0))) };
  }

  /** 字面量转成目标类型，其余的原样返回 */
  private coerce(value: Value, type: Type): Value {
    if (value.type.k !== 'scalar' || type.k !== 'scalar' || value.type.el === type.el) return { type, parts: value.parts };
    return { type, parts: [convert(value.parts[0], value.type.el, type.el)] };
  }

  // —— 调用 ——

  private call({ callee, args }: Extract<Expr, { k: 'call' }>): Binding {
    const { name } = callee;
    const { functions, structs, aliases } = this.shader.module;
    const fn = functions.get(name);
    if (fn) return this.invoke(fn, args);
    if (name === 'arrayLength') {
      const of = args[0].k === 'unary' ? this.place(args[0].of) : null;
      if (!of || !isRef(of) || of.type.k !== 'array') throw new Error('WGSL: arrayLength needs a buffer');
      // 数组前面还有别的成员（offset）
      const root = rootOf(args[0]);
      const bytes = this.bufferAt(this.shader.module.variables.get(root)!.binding!, 1);
      return { type: scalar('u32'), parts: [operate('/', 'u32', operate('-', 'u32', bytes, int(of.offset)), int(strideOf(of.type.of)))] };
    }
    if (name.startsWith('atomic')) return this.atomic(name, args);
    if (structs.has(name) || aliases.has(name) || /^(vec[234]|mat3x3|array|[fiu]32|bool)/.test(name)) return this.construct(this.shader.resolve(callee), args);
    const values = this.sequence(args.map((arg) => () => this.evaluate(arg)));
    if (name === 'bitcast') {
      const type = this.shader.resolve(typeOf(callee.args[0]));
      const from = elementType(values[0].type).el, to = elementType(type).el;
      if (from === to) return { type, parts: values[0].parts };
      const nodes = this.pieces(values[0]).map((node) => reinterpret(node, to));
      return { type, parts: packed(type) ? [compose(nodes)] : nodes };
    }
    return builtin(name, values, this);
  }

  private invoke(fn: FunctionDecl, args: Expr[]): Value {
    const given = this.sequence(args.map((arg) => () => this.operand(arg)));
    const scope: Scope = new Map();
    const inlined = this.shader.inlines(fn.name);
    fn.params.forEach(({ name, type }, i) => {
      const value = given[i];
      // uniform 按引用传进去，用到哪一项才读哪一项
      if (inlined && isRef(value) && value.constant) scope.set(name, value);
      else {
        const { type: to, parts: nodes } = this.coerce(this.read(value), this.shader.resolve(type));
        scope.set(name, { type: to, parts: nodes.map((node) => this.reuse(node)) });
      }
    });
    if (inlined) return this.inline(fn, scope) ?? { type: scalar('bool'), parts: [] };
    const { fn: callee, bindings } = this.shader.helper(fn.name);
    for (const binding of bindings) {
      this.bindings.add(binding);
      if (this.isEntry) this.shared.add(binding);
    }
    const type = fn.result && this.shader.resolve(fn.result);
    const results = callee.results.map((local): Local => ({ type: local.type, mutable: false }));
    this.out.push({ op: 'call', callee, args: [...scope.values()].flatMap((value) => (value as Value).parts), results });
    return { type: type ?? scalar('bool'), parts: results.map(get) };
  }

  private construct(type: Type, args: Expr[]): Value {
    if (!args.length) return this.zero(type);
    const values = this.sequence(args.map((arg) => () => this.evaluate(arg)));
    if (type.k === 'scalar' || type.k === 'vector') return this.assemble(type, values);
    // 矩阵、数组、结构体的各项依次相接
    const wanted = parts(type), nodes: Node[] = [];
    for (const value of values) {
      const [node] = value.parts;
      if (value.type.k === 'scalar') nodes.push(convert(node, value.type.el, wanted[nodes.length].el));
      else nodes.push(...value.parts);
    }
    if (nodes.length !== wanted.length) throw new Error('WGSL: wrong number of components');
    return { type, parts: nodes };
  }

  /** 由标量、更短的向量拼成向量，或转换类型 */
  private assemble(type: Extract<Type, { k: 'scalar' | 'vector' }>, values: Value[]): Value {
    const [first, last] = values;
    if (type.k === 'vector' && first.type.k === 'scalar' && values.length === 1) {
      return { type, parts: this.spread({ type: scalar(type.el), parts: [convert(first.parts[0], first.type.el, type.el)] }, type.n) };
    }
    if (packed(type) && packed(first.type)) {
      if (values.length === 1) return { type, parts: first.parts };
      return { type, parts: [withLane(first.parts[0], 3, this.coerce(last, scalar('f32')).parts[0])] };
    }
    const nodes = values.flatMap((value) => {
      const { el } = elementType(value.type);
      return this.pieces(value).map((node) => convert(node, el, type.el));
    });
    if (nodes.length !== (type.k === 'vector' ? type.n : 1)) throw new Error('WGSL: wrong number of components');
    return { type, parts: packed(type) ? [compose(nodes)] : nodes };
  }

  /** 返回旧值。读写本身不会只做一半，只有先读后写的要用原子指令 */
  private atomic(name: string, [pointer, operand]: Expr[]): Value {
    if (pointer.k !== 'unary') throw new Error('WGSL: atomics take &variable');
    const [place, given] = this.sequence<Binding>([() => this.place(pointer.of), ...(operand ? [() => this.evaluate(operand)] : [])]);
    if (!isRef(place)) throw new Error('WGSL: atomics need memory');
    const { el } = elementType(place.type);
    const to = { ...place, at: this.reuse(place.at) };
    if (name === 'atomicLoad') return this.read(to);
    const value = this.reuse(this.coerce(given as Value, to.type).parts[0]);
    if (name === 'atomicStore') {
      this.store(to, [value]);
      return { type: to.type, parts: [] };
    }
    const where = { op: 'atomic', at: to.at, offset: to.offset } as const;
    const old: Local = { type: 'i32', mutable: true };
    const code = RMW[name];
    if (code) this.out.push({ ...where, code, args: [value], old });
    else {
      // 没有取大、取小的指令：值会变才写，写之前被别的线程改过就用新的旧值重来
      const op = { atomicMin: '<', atomicMax: '>' }[name];
      if (!op) throw new Error(`WGSL: ${name} is not supported`);
      const seen: Local = { type: 'i32', mutable: true };
      const done: Label = { kind: 'label' }, again: Label = { kind: 'label' };
      this.out.push({ op: 'set', local: old, value: this.read(to).parts[0] }, {
        op: 'block', label: done, body: [{
          op: 'loop', label: again, body: [
            { op: 'br', label: done, when: not(operate(op, el, value, get(old))) },
            { ...where, code: COMPARE_EXCHANGE, args: [get(old), value], old: seen },
            { op: 'br', label: done, when: operate('==', el, get(seen), get(old)) },
            { op: 'set', local: old, value: get(seen) },
            { op: 'br', label: again },
          ],
        }],
      });
    }
    return { type: to.type, parts: [this.temporary(get(old))] };
  }
}

/** 先读后写的原子指令，前缀 0xfe */
const RMW: Record<string, number> = { atomicAdd: 0x1e, atomicAnd: 0x2c, atomicOr: 0x33, atomicExchange: 0x41 };
const COMPARE_EXCHANGE = 0x48;

/** 数组、向量、矩阵的一项 */
function elementOf(type: Type): Type {
  if (type.k === 'array') return type.of;
  if (type.k === 'matrix') return type.column;
  if (type.k === 'vector') return scalar(type.el);
  throw new Error(`WGSL: cannot index a ${type.k}`);
}

function slice(of: Value | Variable, type: Type, start: number): Value | Variable {
  const end = start + parts(type).length;
  return isVariable(of) ? { type, locals: of.locals.slice(start, end) } : { type, parts: of.parts.slice(start, end) };
}

/** 数组下标换成字节，步幅都是 4 的倍数，常是 2 的幂 */
function scale(index: Node, stride: number): Node {
  const shift = Math.log2(stride);
  return Number.isInteger(shift) ? operate('<<', 'i32', index, int(shift)) : operate('*', 'i32', index, int(stride));
}

function rootOf(expr: Expr): string {
  while (expr.k === 'unary' || expr.k === 'member' || expr.k === 'index') expr = expr.of;
  return expr.k === 'name' ? expr.name : '';
}
