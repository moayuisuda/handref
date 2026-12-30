/**
 * WGSL 的语法分析，供 wgslCompiler.ts 编译成 WebAssembly。只认布料着色器（shaders/）用到的写法，遇到别的直接报错，
 * 新写的着色器用了没支持的语法时测试会立刻失败，不会悄悄算错。
 */

export type Expr =
  /** kind 为 int、float 的是没写后缀的字面量，类型由另一侧决定 */
  | { k: 'num'; value: number; kind: 'int' | 'float' | 'i32' | 'u32' | 'f32' }
  | { k: 'bool'; value: boolean }
  | { k: 'name'; name: string }
  | { k: 'unary'; op: string; of: Expr }
  | { k: 'binary'; op: string; a: Expr; b: Expr }
  | { k: 'call'; callee: TypeName; args: Expr[] }
  | { k: 'member'; of: Expr; name: string }
  | { k: 'index'; of: Expr; at: Expr };

/** 类型的写法，array<vec4f, N> 的 args 是类型与长度 */
export interface TypeName {
  name: string;
  args: Expr[];
}

export type Stmt =
  | { k: 'declare'; mutable: boolean; name: string; type?: TypeName; value?: Expr }
  /** op 为空时是普通赋值，否则是 += 等复合赋值的运算符 */
  | { k: 'assign'; to: Expr; op: string; value: Expr }
  | { k: 'call'; call: Expr }
  | { k: 'if'; when: Expr; then: Stmt[]; otherwise: Stmt[] }
  | { k: 'for'; init?: Stmt; when?: Expr; update?: Stmt; body: Stmt[] }
  | { k: 'return'; value?: Expr }
  | { k: 'continue' }
  | { k: 'break' }
  | { k: 'block'; body: Stmt[] };

export interface FunctionDecl {
  name: string;
  params: { name: string; type: TypeName; builtin?: string }[];
  result?: TypeName;
  body: Stmt[];
  /** 计算入口的工作组大小，普通函数没有 */
  workgroup?: Expr;
}

export interface Module {
  structs: Map<string, { name: string; type: TypeName }[]>;
  aliases: Map<string, TypeName>;
  consts: Map<string, { type?: TypeName; value: Expr }>;
  /** space：uniform、storage 或 private；binding 只有前两种有 */
  variables: Map<string, { space: string; type: TypeName; binding?: number }>;
  functions: Map<string, FunctionDecl>;
}

const TOKEN = /\s+|\/\/[^\n]*|\/\*[\s\S]*?\*\/|(0x[\da-fA-F]+[ui]?|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[uif]?)|([A-Za-z_]\w*)|(<<=|>>=|->|&&|\|\||<<|>>|[<>=!+\-*/%&|^]=|\+\+|--|[-+*/%&|^~!<>=(){}[\],;:.@])/y;

/** 后面跟 < 时是类型参数而不是小于号的名字 */
const TEMPLATED = new Set(['array', 'atomic', 'bitcast', 'vec2', 'vec3', 'vec4', 'mat3x3']);

/** 运算符由松到紧 */
const LEVELS = [['||'], ['&&'], ['|'], ['^'], ['&'], ['==', '!='], ['<', '>', '<=', '>='], ['<<', '>>'], ['+', '-'], ['*', '/', '%']];

function tokenize(code: string): string[] {
  const tokens: string[] = [];
  TOKEN.lastIndex = 0;
  while (TOKEN.lastIndex < code.length) {
    const at = TOKEN.lastIndex;
    const match = TOKEN.exec(code);
    if (!match) throw new Error(`WGSL: unexpected text "${code.slice(at, at + 30)}"`);
    const token = match[1] ?? match[2] ?? match[3];
    if (token) tokens.push(token);
  }
  return tokens;
}

export function parseWgsl(code: string): Module {
  const tokens = tokenize(code);
  let at = 0;
  const module: Module = { structs: new Map(), aliases: new Map(), consts: new Map(), variables: new Map(), functions: new Map() };

  const fail = (what: string): never => {
    throw new Error(`WGSL: ${what} near "${tokens.slice(Math.max(0, at - 6), at + 6).join(' ')}"`);
  };
  const peek = (token: string) => tokens[at] === token;
  const accept = (token: string) => peek(token) && !!++at;
  const expect = (token: string) => { if (!accept(token)) fail(`expected ${token}`); };
  const name = () => /^[A-Za-z_]/.test(tokens[at] ?? '') ? tokens[at++] : fail('expected a name');
  /** 一串以逗号分开、到 end 为止的项，允许末尾多一个逗号 */
  const list = <T>(end: string, item: () => T): T[] => {
    const out: T[] = [];
    while (!accept(end)) {
      // 嵌套的类型参数一起收尾时，>> 是两个 >
      if (end === '>' && tokens[at] === '>>') {
        tokens[at] = '>';
        break;
      }
      out.push(item());
      if (!peek(end) && !(end === '>' && peek('>>'))) expect(',');
    }
    return out;
  };

  /** 类型参数里的 > 是结束，不参与比较 */
  let inTemplate = false;
  function typeName(): TypeName {
    const type: TypeName = { name: name(), args: [] };
    if (TEMPLATED.has(type.name) && accept('<')) {
      const outer = inTemplate;
      inTemplate = true;
      type.args = list('>', expression);
      inTemplate = outer;
    }
    return type;
  }

  function attributes(): Map<string, Expr[]> {
    const found = new Map<string, Expr[]>();
    while (accept('@')) found.set(name(), accept('(') ? list(')', expression) : []);
    return found;
  }

  function expression(level = 0): Expr {
    if (level === LEVELS.length) return unary();
    let left = expression(level + 1);
    while (LEVELS[level].includes(tokens[at]) && !(inTemplate && (peek('>') || peek('>>')))) {
      const op = tokens[at++];
      left = { k: 'binary', op, a: left, b: expression(level + 1) };
    }
    return left;
  }

  function unary(): Expr {
    const op = tokens[at];
    if (op === '-' || op === '!' || op === '~' || op === '&') {
      at++;
      return { k: 'unary', op, of: unary() };
    }
    return postfix(primary());
  }

  function primary(): Expr {
    if (accept('(')) {
      const outer = inTemplate;
      inTemplate = false;
      const inner = expression();
      inTemplate = outer;
      expect(')');
      return inner;
    }
    const token = tokens[at];
    if (/^[\d.]/.test(token)) {
      at++;
      const hex = token.startsWith('0x');
      const suffix = /[ui]$/.test(token) || (!hex && token.endsWith('f')) ? token.at(-1) : '';
      const value = Number(suffix ? token.slice(0, -1) : token);
      const kind = suffix ? ({ u: 'u32', i: 'i32', f: 'f32' } as const)[suffix as 'u' | 'i' | 'f'] : !hex && /[.eE]/.test(token) ? 'float' : 'int';
      return { k: 'num', value, kind };
    }
    if (token === 'true' || token === 'false') {
      at++;
      return { k: 'bool', value: token === 'true' };
    }
    const type = typeName();
    if (accept('(')) {
      const outer = inTemplate;
      inTemplate = false;
      const args = list(')', expression);
      inTemplate = outer;
      return { k: 'call', callee: type, args };
    }
    // 类型参数里的类型名也走这里，无参数的写成普通的名字
    return type.args.length ? { k: 'call', callee: type, args: [] } : { k: 'name', name: type.name };
  }

  function postfix(of: Expr): Expr {
    for (;;) {
      if (accept('.')) of = { k: 'member', of, name: name() };
      else if (accept('[')) {
        of = { k: 'index', of, at: expression() };
        expect(']');
      } else return of;
    }
  }

  /** 不带分号的语句：声明、赋值、调用。for 的括号里也是它 */
  function simple(): Stmt {
    if (peek('let') || peek('var') || peek('const')) {
      const mutable = tokens[at++] === 'var';
      const id = name();
      const type = accept(':') ? typeName() : undefined;
      return { k: 'declare', mutable, name: id, type, value: accept('=') ? expression() : undefined };
    }
    const to = unary();
    const op = tokens[at];
    if (op === '++' || op === '--') {
      at++;
      return { k: 'assign', to, op: op[0], value: { k: 'num', value: 1, kind: 'int' } };
    }
    if (op?.endsWith('=') && !['==', '!=', '<=', '>='].includes(op)) {
      at++;
      return { k: 'assign', to, op: op.slice(0, -1), value: expression() };
    }
    if (to.k !== 'call') fail('expected a statement');
    return { k: 'call', call: to };
  }

  function block(): Stmt[] {
    expect('{');
    const body: Stmt[] = [];
    while (!accept('}')) if (!accept(';')) body.push(statement());
    return body;
  }

  function statement(): Stmt {
    if (peek('{')) return { k: 'block', body: block() };
    if (accept('if')) {
      const when = expression();
      const then = block();
      const otherwise = accept('else') ? (peek('if') ? [statement()] : block()) : [];
      return { k: 'if', when, then, otherwise };
    }
    if (accept('for')) {
      expect('(');
      const init = peek(';') ? undefined : simple();
      expect(';');
      const when = peek(';') ? undefined : expression();
      expect(';');
      const update = peek(')') ? undefined : simple();
      expect(')');
      return { k: 'for', init, when, update, body: block() };
    }
    let out: Stmt;
    if (accept('return')) out = { k: 'return', value: peek(';') ? undefined : expression() };
    else if (accept('continue')) out = { k: 'continue' };
    else if (accept('break')) out = { k: 'break' };
    else out = simple();
    expect(';');
    return out;
  }

  while (at < tokens.length) {
    if (accept(';')) continue;
    const attrs = attributes();
    if (accept('struct')) {
      const id = name();
      expect('{');
      module.structs.set(id, list('}', () => {
        const member = name();
        expect(':');
        return { name: member, type: typeName() };
      }));
    } else if (accept('alias')) {
      const id = name();
      expect('=');
      module.aliases.set(id, typeName());
      expect(';');
    } else if (accept('const')) {
      const id = name();
      const type = accept(':') ? typeName() : undefined;
      expect('=');
      module.consts.set(id, { type, value: expression() });
      expect(';');
    } else if (accept('var')) {
      expect('<');
      const [space] = list('>', name);
      const id = name();
      expect(':');
      const [number] = attrs.get('binding') ?? [];
      module.variables.set(id, { space, type: typeName(), binding: number?.k === 'num' ? number.value : undefined });
      expect(';');
    } else if (accept('fn')) {
      const id = name();
      expect('(');
      const params = list(')', () => {
        const [builtin] = attributes().get('builtin') ?? [];
        const param = name();
        expect(':');
        return { name: param, type: typeName(), builtin: builtin?.k === 'name' ? builtin.name : undefined };
      });
      const result = accept('->') ? typeName() : undefined;
      module.functions.set(id, { name: id, params, result, workgroup: attrs.get('workgroup_size')?.[0], body: block() });
    } else fail('unknown declaration');
  }
  return module;
}
