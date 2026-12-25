import { describe, expect, it, vi } from 'vitest';
import { SHIRT_BUTTONS } from '../src/garment/garments';
import { migrateStoredData } from '../src/migrate';
import { anglesById } from '../src/hand/presets';
import type { Framing } from '../src/render/CameraRig';
import { loadSettings, observeSettings } from '../src/settings';
import {
  Store, applyPreset, applyTorsoPreset, applyTracking, createInitialState, freezeTracking, setAngle, setSubject, setTorsoAngles,
} from '../src/state';
import { HALVES } from '../src/torso/figures';

const framing: Framing = { manual: true, position: [0.2, 0.1, 0.5], target: [0.03, 0, 0], up: [0, 1, 0] };

describe('本地配置', () => {
  it('首次打开骨感为 30%，手动设为零后，双手预设、微调、着色和构图均可恢复', () => {
    const { state } = loadSettings('zh', () => null);
    expect(state.boniness).toBe(0.3);
    const store = new Store(state);
    const snapshot = observeSettings(store, { framing });
    store.update((s) => {
      s.boniness = 0;
      s.handsMode = 'both';
      applyPreset(s, 'fist');
      s.editSide = 'left';
      applyPreset(s, 'victory');
      setAngle(s, 0, 0.25);
      s.shading.mode = 'lineart';
      s.shading.lineShade = true;
      s.shading.lineWidth = 2.5;
      s.shading.lineThreshold = 7;
      s.shading.toonSteps = 3;
      s.light.azimuth = 120;
      s.view.fov = 52;
      s.view.background = '#787878';
    });
    // JSON 会将 -0 写成 0，微调角度按数值比较。
    const { angles, ...settings } = store.get();
    expect(loadSettings('en', snapshot)).toEqual({
      state: { ...settings, locale: 'en', angles: { right: angles.right, left: angles.left.map((a) => expect.closeTo(a, 12)) } },
      framing,
    });
  });

  it('实时追踪保留之前的姿势和构图，定格才保存新角度，重开后不启动摄像头或倒计时', () => {
    const store = new Store(createInitialState('zh'));
    const rig = { framing };
    const snapshot = observeSettings(store, rig);
    store.update((s) => applyPreset(s, 'pinch'));
    store.update((s) => {
      s.source = 'camera';
      s.tracking.timerSeconds = 10;
      s.tracking.countdown = 4;
    });
    rig.framing = { ...framing, position: [0, 0, 0.4] };
    store.update((s) => applyTracking(s, { sides: ['left'], angles: { left: anglesById('open') } }));
    const restored = loadSettings('en', snapshot);
    expect(restored.framing).toEqual(framing);
    expect(restored.state.presetId.right).toBe('pinch');
    expect(restored.state.singleSide).toBe('right');
    expect(restored.state.source).toBe('preset');
    expect(restored.state.tracking).toEqual({ starting: null, frozen: false, timerSeconds: 10, countdown: null });

    store.update((s) => freezeTracking(s, { left: anglesById('claw') }));
    store.update((s) => (s.tracking.frozen = false));
    store.update((s) => applyTracking(s, { sides: ['right'], angles: { right: anglesById('fist') } }));
    const { state } = loadSettings('en', snapshot);
    expect(state.singleSide).toBe('left');
    expect(state.angles.left).toEqual(anglesById('claw'));
    expect(state.presetId.left).toBeNull();
  });

  it('下装保留裙长和风，上下半身各自的衣服与姿势（与手也各自独立），微调后保存角度，编辑模式、定格不保存', () => {
    const store = new Store(createInitialState('zh'));
    const snapshot = observeSettings(store, { framing });
    store.update((s) => {
      setSubject(s, 'lower');
      s.garment.upperFigure = 'female';
      s.garment.lower.kind = 'trousers';
      s.garment.pleatedLength = 68;
      expect(s.garment.wind).toEqual({ speed: 2.5, azimuth: 90 });
      s.garment.wind.speed = 3;
      s.garment.wind.azimuth = 0;
      s.garment.held = true;
      applyTorsoPreset(s, 'lower', 'sit');
      applyTorsoPreset(s, 'upper', 'akimbo');
      s.garment.sleeve = 0.5;
      s.garment.unbuttoned = 0b0010100;
      applyPreset(s, 'fist');
    });
    expect(loadSettings('zh', snapshot).state.garment.lower.presetId).toBe('sit');
    store.update((s) => {
      s.garment.fineTuning = true;
      s.garment.lower.editing = 1;
      setTorsoAngles(s, 'lower', s.garment.lower.angles.map((a, i) => (i === 0 ? 0.15 : a)));
    });
    const { subject, garment, presetId } = loadSettings('zh', snapshot).state;
    expect(subject).toBe('lower');
    expect(garment.pleatedLength).toBe(68);
    expect(garment.wind).toEqual({ speed: 3, azimuth: 0 });
    store.update((s) => (s.garment.wind.speed = 0));
    expect(loadSettings('zh', snapshot).state.garment.wind.speed).toBe(0);
    expect(garment.lower.kind).toBe('trousers');
    expect(garment.lower.presetId).toBeNull();
    expect(garment.lower.seat?.id).toBe('sit');
    expect(garment.lower.seat?.board).toBe(true);
    expect(garment.lower.angles[0]).toBeCloseTo(0.15);
    expect(garment.upperFigure).toBe('female');
    expect(garment.upper.presetId).toBe('akimbo');
    expect(presetId.right).toBe('fist');
    expect([garment.fineTuning, garment.held, garment.lower.editing]).toEqual([false, false, null]);
    expect(garment.sleeve).toBe(0.5);
    expect(garment.unbuttoned).toBe(0b0010100);
  });

  it.each(HALVES)('切到褶皱时关闭摄像头（%s）', (half) => {
    const state = createInitialState('zh');
    state.source = 'camera';
    setSubject(state, half);
    expect(state.source).toBe('preset');
  });

  it('打开网页时把旧设置的短袖换成袖长，其余原样保留，再跑一遍不变', async () => {
    const store = new Store(createInitialState('zh'));
    store.update((s) => {
      setSubject(s, 'upper');
      s.boniness = 0.8;
      s.garment.tuning.shirt.stiffness = 2;
      s.garment.sleeve = 0.75;
    });
    const old = JSON.parse(observeSettings(store, { framing })());
    old.garment.sleeve = 'short';
    let saved = JSON.stringify(old);
    vi.stubGlobal('localStorage', { getItem: () => saved, setItem: (_: string, data: string) => (saved = data) });
    try {
      await migrateStoredData();
      expect(loadSettings('zh')).toEqual({ state: store.get(), framing });
      const once = saved;
      await migrateStoredData();
      expect(saved).toBe(once);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('损坏的配置不能将非法关节角或无效相机写入场景', () => {
    const store = new Store(createInitialState('en'));
    const data = JSON.parse(observeSettings(store, { framing })());
    for (const invalid of [
      { ...data, pose: { ...data.pose, right: [42] } },
      { ...data, framing: { ...framing, position: framing.target } },
      { ...data, style: 'unknown' },
      { ...data, garment: { ...data.garment, lower: { ...data.garment.lower, kind: 'shirt' } } },
      { ...data, garment: { ...data.garment, upper: { ...data.garment.upper, pose: [1] } } },
      { ...data, garment: { ...data.garment, pleatedLength: 1000 } },
      { ...data, garment: { ...data.garment, wind: { speed: 99, azimuth: 0 } } },
      { ...data, garment: { ...data.garment, sleeve: 3 } },
      { ...data, garment: { ...data.garment, unbuttoned: 0.5 } },
      { ...data, garment: { ...data.garment, unbuttoned: 1 << SHIRT_BUTTONS } },
      { ...data, shading: { ...data.shading, toonSteps: 4 } },
      { ...data, shading: { ...data.shading, lineWidth: 8 } },
      { ...data, shading: { ...data.shading, lineThreshold: 0 } },
    ]) {
      expect(loadSettings('zh', () => JSON.stringify(invalid))).toEqual({ state: createInitialState('zh'), framing: null });
    }
  });
});
