import { Vector3 } from 'three';
import { afterEach, expect, it, vi } from 'vitest';
import { CameraRig, type Framing } from '../src/render/CameraRig';

const front: Framing = { position: [0, 0, 1], target: [0, 0, 0], up: [0, 1, 0] };

// 只提供 Three 控制器需要的事件目标和画布尺寸，拖动由实际控制器处理。
function viewport() {
  vi.stubGlobal('window', Object.assign(new EventTarget(), { pageXOffset: 0, pageYOffset: 0 }));
  const doc = Object.assign(new EventTarget(), { documentElement: { clientLeft: 0, clientTop: 0 } });
  const canvas = Object.assign(new EventTarget(), {
    ownerDocument: doc, style: { cursor: '' }, clientWidth: 960, clientHeight: 600,
    getBoundingClientRect() { return { left: 0, top: 0, width: this.clientWidth, height: this.clientHeight }; },
    setPointerCapture() {}, releasePointerCapture() {},
  });
  let mode: 'trackball' | 'orbit' = 'trackball';
  const rig = new CameraRig(canvas as unknown as HTMLElement, () => mode);
  function resize(width: number, height: number) {
    canvas.clientWidth = width;
    canvas.clientHeight = height;
    rig.resize(width, height);
  }
  resize(canvas.clientWidth, canvas.clientHeight);
  rig.restore(front);
  function drag(dy: number, pointerType = 'mouse', button = 0) {
    function send(type: string, y: number) {
      const target = type === 'pointerdown' ? canvas : doc;
      target.dispatchEvent(Object.assign(new Event(type), {
        pointerId: 1, pointerType, button, clientX: 100, pageX: 100, clientY: y, pageY: y,
      }));
      rig.update(1 / 60);
    }
    send('pointerdown', 20);
    for (let i = 1; i <= 10; i++) send('pointermove', 20 + dy * i / 10);
    send('pointerup', 20 + dy);
  }
  return { rig, canvas, resize, drag, showGarment() { mode = 'orbit'; rig.restore(front); } };
}

afterEach(() => vi.unstubAllGlobals());

it.each(['mouse', 'touch'])('%s 连续越过手指和手腕，缩放画布后仍可转满一圈，切回人台保持直立', (pointer) => {
  const { rig, resize, drag, showGarment } = viewport();
  const { camera } = rig;
  drag(300, pointer);
  expect(camera.position.z).toBeCloseTo(-1);
  expect(camera.up.y).toBeCloseTo(-1);
  const inverted = rig.framing;
  resize(375, 320);
  drag(160, pointer);
  expect(camera.position.z).toBeCloseTo(1);
  expect(camera.up.y).toBeCloseTo(1);
  rig.restore(inverted);
  drag(80, pointer);
  expect(camera.position.y).toBeCloseTo(-1);
  showGarment();
  drag(160, pointer);
  expect(camera.position.y).toBeCloseTo(1);
  expect(camera.up.y).toBeCloseTo(1);
});

it('手部翻转后平移不改变朝向和距离，返回正立预设时没有瞬间翻面', () => {
  const { rig, drag } = viewport();
  const { camera, target } = rig;
  drag(300);
  const before = camera.quaternion.clone();
  drag(90, 'mouse', 2);
  expect(target.length()).toBeGreaterThan(0);
  expect(camera.position.distanceTo(target)).toBeCloseTo(1);
  expect(camera.quaternion.angleTo(before)).toBeCloseTo(0);
  rig.look(new Vector3(0, 0, -1), new Vector3(0, 1, 0), 0.12);
  for (let i = 0; i < 50; i++) {
    const prev = camera.quaternion.clone();
    rig.update(1 / 60);
    expect(camera.quaternion.angleTo(prev)).toBeLessThan(0.16);
  }
  expect(camera.up.y).toBeCloseTo(1);
  expect(camera.position.z).toBeLessThan(0);
  expect(rig.manual).toBe(false);
});

it('人台切换视角和还原构图后，画布光标仍由布料工具的样式控制', () => {
  const { rig, canvas, showGarment } = viewport();
  showGarment();
  rig.look(new Vector3(1, 0, 0), new Vector3(0, 1, 0), 0.5);
  for (let i = 0; i < 60; i++) rig.update(1 / 60);
  expect(canvas.style.cursor).toBe('');
  rig.restore(front);
  expect(canvas.style.cursor).toBe('');
});
