import { icon, type IconName } from './icons';
import type { Store } from '../state';

/**
 * 与 Store 双向绑定的通用表单组件。每个组件：用户操作 → store.update；store 变化 → 刷新自身显示。
 * 组件只认识 get/set 绑定，不关心具体状态结构；文字也可以随状态变化（如界面语言），见 Text。
 */
export interface Binding<T, V> {
  get: (s: Readonly<T>) => V;
  set: (s: T, v: V) => void;
}

type Attrs = Record<string, string>;

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Attrs = {},
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  el.append(...children);
  return el;
}

/** 状态变化时执行 render，并立即执行一次 */
export function watch<T extends object>(store: Store<T>, render: (s: Readonly<T>) => void): void {
  render(store.get());
  store.subscribe(render);
}

/** 控件上的文字：固定的字符串，或随状态变化（如随界面语言切换）的文字 */
export type Text<T> = string | ((s: Readonly<T>) => string);
/** 控件的标签：文字，或现成的节点（控件绑定的不是文字所依赖的那个 Store 时，由调用方给出已绑定的文字节点） */
export type Label<T> = Text<T> | Node;

/** 文字节点：随状态变化的文字在状态更新时改写 */
export function text<T extends object>(store: Store<T>, t: Label<T>): Node {
  if (t instanceof Node) return t;
  if (typeof t === 'string') return document.createTextNode(t);
  const node = document.createTextNode('');
  watch(store, (s) => {
    const value = t(s);
    if (node.data !== value) node.data = value;
  });
  return node;
}

/** 元素属性（如提示用的 title）随状态更新 */
function attr<T extends object>(store: Store<T>, el: Element, name: string, t: Text<T>): void {
  if (typeof t === 'string') el.setAttribute(name, t);
  else watch(store, (s) => el.setAttribute(name, t(s)));
}

/** 面板的一级分区：标题 + 内容，始终展开；hint 为标题右侧的一句小字提示 */
export function section<T extends object>(store: Store<T>, symbol: IconName, title: Text<T>, children: Node[], hint?: Text<T>): HTMLElement {
  const heading = h('h2', { class: 'section-head' }, icon(symbol), text(store, title), ...(hint ? [h('span', { class: 'section-hint' }, text(store, hint))] : []));
  return h('section', { class: 'section' }, heading, h('div', { class: 'section-body' }, ...children));
}

/** 分区内的折叠组（细边框卡片）：放不常调的内容，初始收起 */
export function foldout<T extends object>(store: Store<T>, title: Text<T>, children: Node[]): HTMLElement {
  return h('details', { class: 'foldout' }, h('summary', {}, text(store, title)), h('div', { class: 'section-body' }, ...children));
}

function rowLabel<T extends object>(store: Store<T>, label: Text<T>): HTMLSpanElement {
  return h('span', { class: 'row-label' }, text(store, label));
}

/** help：标题旁加一个小问号，点开后在控件下面显示这段说明 */
export function row<T extends object>(store: Store<T>, label: Text<T>, control: Node, help?: Text<T>): HTMLElement {
  const row = h('div', { class: 'row' }, rowLabel(store, label), control);
  if (help) row.firstElementChild!.append(helpButton(store, label, row, help));
  return row;
}

export interface Option<T, V> {
  value: V;
  label: Label<T>;
  /** 悬停提示，默认同文字标签 */
  title?: Text<T>;
}

/** 选项按钮的悬停提示：给了 title 用 title，标签是文字时用标签 */
function optionTitle<T extends object, V>(store: Store<T>, el: Element, o: Option<T, V>): void {
  const title = o.title ?? (o.label instanceof Node ? undefined : o.label);
  if (title !== undefined) attr(store, el, 'title', title);
}

function pressed(button: HTMLButtonElement, active: boolean): void {
  const value = String(active);
  if (button.getAttribute('aria-pressed') !== value) button.setAttribute('aria-pressed', value);
}

/** 分段选择器 */
export function segmented<T extends object, const V>(store: Store<T>, options: Option<T, V>[], bind: Binding<T, V>): HTMLElement {
  return choices(store, options, bind.get, (value) => store.update((s) => bind.set(s, value)));
}

/** 与 segmented 相同，选中后交给 choose 处理，不直接写入状态 */
export function choices<T extends object, const V>(store: Store<T>, options: Option<T, V>[], current: (s: Readonly<T>) => V, choose: (value: V) => void): HTMLElement {
  const buttons = options.map((o) => {
    const b = h('button', { type: 'button' }, text(store, o.label));
    optionTitle(store, b, o);
    b.addEventListener('click', () => choose(o.value));
    return b;
  });
  watch(store, (s) => buttons.forEach((b, i) => pressed(b, options[i].value === current(s))));
  return h('div', { class: 'segmented', role: 'group' }, ...buttons);
}

/** 原生下拉框，选项文字跟随界面语言切换。 */
export function select<T extends object, const V extends string>(
  store: Store<T>,
  options: { value: V; label: Text<T> }[],
  initial: V,
  choose: (value: V) => void,
): HTMLSelectElement {
  const items = options.map(({ value, label }) => h('option', { value }, text(store, label)));
  const el = h('select', { class: 'select' }, ...items);
  el.value = initial;
  el.addEventListener('change', () => choose(el.value as V));
  return el;
}

/** 色块选择：每个选项直接显示为它的颜色（肤色、衣服、背景） */
export function swatches<T extends object, const V extends string>(store: Store<T>, colors: readonly V[], bind: Binding<T, V>): HTMLElement {
  const buttons = colors.map((color) => {
    const b = h('button', { type: 'button', class: 'swatch', title: color, 'aria-label': color });
    b.style.background = color;
    b.addEventListener('click', () => store.update((s) => bind.set(s, color)));
    return b;
  });
  watch(store, (s) => buttons.forEach((b, i) => pressed(b, colors[i] === bind.get(s))));
  return h('div', { class: 'swatches' }, ...buttons);
}

/** 按钮网格：用于手型、布局、光照预设等「点一下即应用」的选项 */
export function chips<T extends object, V extends string | number>(
  store: Store<T>,
  items: Option<T, V>[],
  isActive: (s: Readonly<T>, id: V) => boolean,
  pick: (s: T, id: V) => void,
  columns = 4,
): HTMLElement {
  const buttons = items.map((item) => {
    const b = h('button', { type: 'button', class: 'chip' }, text(store, item.label));
    optionTitle(store, b, item);
    b.addEventListener('click', () => store.update((s) => pick(s, item.value)));
    return b;
  });
  watch(store, (s) => buttons.forEach((b, i) => pressed(b, isActive(s, items[i].value))));
  const grid = h('div', { class: 'chips' }, ...buttons);
  grid.style.setProperty('--columns', String(columns));
  return grid;
}

export interface SliderSpec<T> {
  min: number;
  max: number;
  step: number;
  format?: (v: number) => string;
  /** 滑杆左右两侧的说明（如「长焦」「广角」） */
  ends?: [Text<T>, Text<T>];
}

export function slider<T extends object>(store: Store<T>, label: Text<T>, spec: SliderSpec<T>, bind: Binding<T, number>): HTMLElement {
  const input = h('input', { type: 'range', min: String(spec.min), max: String(spec.max), step: String(spec.step) });
  const tip = h('span', { class: 'slider-tip', 'aria-hidden': 'true' });
  const track = h('span', { class: 'slider-track' }, input, tip);
  // 滑杆紧贴面板或设置浮层的上边缘时，将浮层放到圆钮下方。
  input.addEventListener('pointerdown', () => {
    const panel = input.closest('.panel, .settings')!;
    const room = input.getBoundingClientRect().top - panel.getBoundingClientRect().top;
    tip.classList.toggle('below', room < tip.offsetHeight + 4);
  });
  input.addEventListener('input', () => store.update((s) => bind.set(s, Number(input.value))));
  watch(store, (s) => {
    const v = bind.get(s);
    if (Number(input.value) !== v) input.value = String(v);
    const value = spec.format ? spec.format(v) : String(v);
    if (tip.textContent !== value) {
      tip.textContent = value;
      input.setAttribute('aria-valuetext', value);
    }
    track.style.setProperty('--fraction', String((input.valueAsNumber - spec.min) / (spec.max - spec.min)));
  });
  const row = h('label', { class: 'slider' }, rowLabel(store, label));
  const end = (t: Text<T>) => h('span', { class: 'slider-end' }, text(store, t));
  if (spec.ends) row.append(end(spec.ends[0]), track, end(spec.ends[1]));
  else row.append(track);
  return row;
}

/** 小问号：点开、收起 row 末尾的一段说明 */
function helpButton<T extends object>(store: Store<T>, label: Text<T>, row: HTMLElement, help: Text<T>): HTMLButtonElement {
  const note = h('span', { class: 'hint help-note', hidden: '' }, text(store, help));
  const button = h('button', { type: 'button', class: 'help', 'aria-expanded': 'false' }, '?');
  attr(store, button, 'aria-label', (s) => `${typeof label === 'string' ? label : label(s)} ?`);
  button.addEventListener('click', () => {
    note.hidden = !note.hidden;
    button.setAttribute('aria-expanded', String(!note.hidden));
  });
  row.append(note);
  return button;
}

export function toggle<T extends object>(store: Store<T>, label: Text<T>, bind: Binding<T, boolean>): HTMLElement {
  const input = h('input', { type: 'checkbox' });
  input.addEventListener('change', () => store.update((s) => bind.set(s, input.checked)));
  watch(store, (s) => (input.checked = bind.get(s)));
  return h('label', { class: 'toggle' }, rowLabel(store, label), input, h('span', { class: 'toggle-track' }));
}

type ButtonLabel<T> = Text<T> | { icon: IconName; label: Text<T> };

export function button<T extends object>(store: Store<T>, label: ButtonLabel<T>, onClick: () => void, cls = ''): HTMLButtonElement {
  const b = h('button', { type: 'button', class: `button ${cls}`.trim() });
  if (typeof label === 'object') {
    b.append(icon(label.icon));
    attr(store, b, 'title', label.label);
    attr(store, b, 'aria-label', label.label);
  } else {
    b.append(text(store, label));
  }
  b.addEventListener('click', onClick);
  return b;
}

/** 按下后保持高亮、再按弹起的按钮 */
export function toggleButton<T extends object>(store: Store<T>, label: ButtonLabel<T>, bind: Binding<T, boolean>, cls = ''): HTMLButtonElement {
  const b = button(store, label, () => store.update((s) => bind.set(s, !bind.get(s))), cls);
  watch(store, (s) => pressed(b, bind.get(s)));
  return b;
}

/** 把内容作为文件下载；安卓应用里由应用存进手机 */
export function download(blob: Blob, filename: string): void {
  if (window.handrefFiles) {
    const reader = new FileReader();
    reader.onload = () => window.handrefFiles!.save(filename, blob.type, (reader.result as string).split(',')[1]);
    reader.readAsDataURL(blob);
    return;
  }
  const a = h('a', { href: URL.createObjectURL(blob), download: filename });
  a.click();
  URL.revokeObjectURL(a.href);
}

/** 一组相关的控件：组内间距小于组间间距，靠间距而不是标题或分隔线表达分组 */
export function group(...children: Node[]): HTMLElement {
  return h('div', { class: 'group' }, ...children);
}

/** 根据状态显示/隐藏元素 */
export function showWhen<T extends object, E extends HTMLElement>(store: Store<T>, el: E, visible: (s: Readonly<T>) => boolean): E {
  watch(store, (s) => (el.hidden = !visible(s)));
  return el;
}
