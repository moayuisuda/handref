import { MESSAGES } from '../i18n';
import {
  BoxGeometry,
  ConeGeometry,
  CylinderGeometry,
  DirectionalLight,
  DoubleSide,
  EdgesGeometry,
  GridHelper,
  Group,
  HemisphereLight,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  NeutralToneMapping,
  PlaneGeometry,
  Quaternion,
  SRGBColorSpace,
  Scene,
  SphereGeometry,
  Vector2,
  Vector3,
  WebGLRenderer,
} from 'three';
import { lightAngles, lightDirection, wrapAzimuth } from '../render/Lighting';
import type { AppState, Store } from '../state';
import { h, watch } from './controls';
import { boxCamera, fitBox, layerOf, LightBoxDrag, ROOM, wallPoint } from './lightBoxGeometry';

/** 房间中心代表手的球（半径） */
const SUBJECT = 0.22;
const BULB = 0.07;
const UP = new Vector3(0, 1, 0);

/** 六面墙的高亮面（半透明填充 + 描边），按 wallPoint 的轴与正负侧取用 */
function wallHighlights(accent: string): Group[][] {
  const fill = new MeshBasicMaterial({ color: accent, toneMapped: false, transparent: true, opacity: 0.3, side: DoubleSide, depthWrite: false });
  const edge = new LineBasicMaterial({ color: accent, toneMapped: false, transparent: true, opacity: 0.8 });
  // 各轴墙面的尺寸与把平面（默认朝 +Z）转到该轴上的旋转
  const faces: [number, number, (g: Group) => void][] = [
    [ROOM.z * 2, ROOM.y * 2, (g) => (g.rotation.y = Math.PI / 2)],
    [ROOM.x * 2, ROOM.z * 2, (g) => (g.rotation.x = Math.PI / 2)],
    [ROOM.x * 2, ROOM.y * 2, () => {}],
  ];
  return faces.map(([w, hgt, orient], axis) =>
    [-1, 1].map((sign) => {
      const plane = new PlaneGeometry(w, hgt);
      const g = new Group().add(new Mesh(plane, fill), new LineSegments(new EdgesGeometry(plane), edge));
      orient(g);
      g.position.setComponent(axis, sign * ROOM.getComponent(axis));
      g.visible = false;
      return g;
    }),
  );
}

/**
 * 光照盒子：主光画成房间里的一盏灯，箭头从灯指向中间的手（灰球按同样的光照着色，看得出明暗交界的位置），灯所在的墙高亮。
 * 沿盒面拖动，越过外轮廓时继续沿相邻面移动。获得焦点后方向键微调（Shift 每次 10°）。
 */
export function lightBox(store: Store<AppState>): HTMLElement {
  const renderer = new WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = NeutralToneMapping;
  const canvas = renderer.domElement;
  canvas.className = 'light-box-canvas';
  canvas.tabIndex = 0;

  const scene = new Scene();
  const camera = boxCamera(1);

  // 房间：棱线、地面网格、灯所在墙的高亮
  scene.add(new LineSegments(new EdgesGeometry(new BoxGeometry(ROOM.x * 2, ROOM.y * 2, ROOM.z * 2)), new LineBasicMaterial({ color: '#8f8f8f', transparent: true, opacity: 0.55 })));
  const grid = new GridHelper(ROOM.x * 2, 8, '#b4b4b4', '#dadada');
  grid.position.y = -ROOM.y;
  scene.add(grid);
  const highlight = getComputedStyle(document.documentElement).getPropertyValue('--highlight').trim();
  const walls = wallHighlights(highlight);
  scene.add(...walls.flat());

  // 手：受同一光照的灰球
  const subject = new Mesh(new SphereGeometry(SUBJECT, 48, 32), new MeshStandardMaterial({ color: '#d9d3ca', roughness: 0.85 }));
  const key = new DirectionalLight('#fff6ec', 1);
  const hemi = new HemisphereLight('#f2f4ff', '#3a3430', 1);
  scene.add(subject, key, key.target, hemi);

  // 灯：灯泡 + 指向手的箭头（箭身、箭头沿局部 +Y，整体转到灯 → 手的方向）
  const accent = new MeshBasicMaterial({ color: highlight, toneMapped: false });
  const bulb = new Mesh(new SphereGeometry(BULB, 24, 16), accent);
  const shaft = new Mesh(new CylinderGeometry(0.018, 0.018, 1, 12), accent);
  const head = new Mesh(new ConeGeometry(0.055, 0.14, 20), accent);
  const arrow = new Group().add(shaft, head);
  scene.add(bulb, arrow);

  const render = () => renderer.render(scene, camera);
  const position = new Vector3();
  const direction = new Vector3();
  const toward = new Vector3();
  const orient = new Quaternion();
  const readout = h('div', { class: 'light-box-readout' });

  // 状态 → 灯的位置、箭头、所在墙的高亮、灰球的光照、角度读数
  watch(store, (s) => {
    const { azimuth, elevation, intensity, ambient } = s.light;
    lightDirection(azimuth, elevation, direction);
    const wall = wallPoint(direction, position);
    walls.forEach((pair, axis) => pair.forEach((g, i) => (g.visible = axis === wall.axis && (i === 1) === wall.sign > 0)));
    bulb.position.copy(position);
    // 箭头从灯泡边缘指到灰球表面外一点
    const start = BULB * 1.4;
    const headLength = 0.14;
    shaft.scale.y = Math.max(position.length() - SUBJECT - 0.06 - start - headLength, 0.001);
    shaft.position.y = start + shaft.scale.y / 2;
    head.position.y = start + shaft.scale.y + headLength / 2;
    arrow.position.copy(position);
    arrow.quaternion.copy(orient.setFromUnitVectors(UP, toward.copy(direction).negate()));
    key.position.copy(direction);
    key.intensity = intensity;
    hemi.intensity = ambient * 0.8;
    readout.textContent = MESSAGES[s.locale].light.direction(azimuth, elevation);
    canvas.setAttribute('aria-label', MESSAGES[s.locale].light.title + ' · ' + readout.textContent);
    render();
  });

  const aim = (azimuth: number, elevation: number) => {
    const next = { azimuth: wrapAzimuth(Math.round(azimuth)), elevation: Math.round(Math.min(90, Math.max(-90, elevation))) };
    const { light } = store.get();
    if (next.azimuth !== light.azimuth || next.elevation !== light.elevation) store.update((s) => Object.assign(s.light, next));
  };

  const pointer = new Vector2();
  const hit = new Vector3();
  let drag: { id: number; path: LightBoxDrag } | null = null;
  const follow = (e: PointerEvent) => {
    if (!drag || drag.id !== e.pointerId) return;
    const r = canvas.getBoundingClientRect();
    pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2);
    if (!drag.path.move(pointer, hit)) return;
    const { azimuth, elevation } = lightAngles(hit);
    aim(azimuth, elevation);
  };
  canvas.addEventListener('pointerdown', (e) => {
    if (drag || e.button !== 0) return;
    e.preventDefault();
    canvas.focus({ preventScroll: true });
    // 让画布继续接收越过边框后的移动，松手或系统取消时自动释放。
    canvas.setPointerCapture(e.pointerId);
    drag = { id: e.pointerId, path: new LightBoxDrag(camera, layerOf(position, camera.position)) };
    follow(e);
  });
  canvas.addEventListener('pointermove', follow);
  canvas.addEventListener('pointerup', follow);
  canvas.addEventListener('lostpointercapture', (e) => {
    if (drag?.id === e.pointerId) drag = null;
  });

  const STEPS: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
  canvas.addEventListener('keydown', (e) => {
    const step = STEPS[e.key];
    if (!step) return;
    e.preventDefault();
    const { azimuth, elevation } = store.get().light;
    const n = e.shiftKey ? 10 : 1;
    aim(azimuth + step[0] * n, elevation + step[1] * n);
  });

  const container = h('div', { class: 'light-box' }, canvas, readout);
  // 按内容宽度（不含内边距：移动端左右留出滑动页面的空白）定画布尺寸
  new ResizeObserver(([entry]) => {
    const width = Math.round(entry.contentRect.width);
    if (width === 0) return;
    // 画布与房间正面同比例，前墙四周留边均匀
    const height = Math.round((width * ROOM.y) / ROOM.x);
    renderer.setSize(width, height);
    fitBox(camera, width / height);
    render();
  }).observe(container);
  return container;
}
