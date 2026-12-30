import { describe, expect, it, vi } from 'vitest';
import { KINDS, SHIRT_BUTTONS, type OutfitKind } from '../src/garment/garments';
import type { WindState } from '../src/garment/Wind';
import { migrateStoredData } from '../src/migrate';
import { anglesById } from '../src/hand/presets';
import type { Framing } from '../src/render/CameraRig';
import { loadSettings, observeSettings } from '../src/settings';
import {
  Store, applyPreset, applyTorsoPreset, applyTracking, createInitialState, freezeTracking, setAngle, setScene, setSubject, setTorsoAngles,
} from '../src/state';
import { CATEGORIES } from '../src/torso/figures';
import { TORSO_DOFS } from '../src/torso/joints';
import { torsoAnglesById } from '../src/torso/presets';
import { baseName } from '../src/torso/skeleton';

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
      s.shading.seeThrough = true;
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
      for (const kind of ['trousers', 'daxiushan'] as const) expect(s.garment.wind[kind]).toEqual({ speed: 2.5, azimuth: 90 });
      expect(s.garment.wind.shirt.speed).toBe(0);
      s.garment.wind.trousers = { speed: 3, azimuth: 0 };
      s.garment.held = true;
      applyTorsoPreset(s, 'lower', 'sit');
      applyTorsoPreset(s, 'upper', 'akimbo');
      s.garment.sleeve = 0.5;
      s.garment.unbuttoned = 0b0010100;
      s.garment.chosenDetail = 0.25;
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
    expect(garment.wind.trousers).toEqual({ speed: 3, azimuth: 0 });
    expect(garment.wind.pleated).toEqual({ speed: 2.5, azimuth: 90 });
    store.update((s) => (s.garment.wind.trousers.speed = 0));
    expect(loadSettings('zh', snapshot).state.garment.wind.trousers.speed).toBe(0);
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
    expect(garment.chosenDetail).toBe(0.25);
  });

  it.each(CATEGORIES)('切到褶皱时关闭摄像头（%s）', (category) => {
    const state = createInitialState('zh');
    state.source = 'camera';
    setSubject(state, category);
    expect(state.source).toBe('preset');
  });

  it.each([
    ['只有下装的风', { speed: 0, azimuth: 90 }, (g: any, lower: WindState) => (g.wind = lower)],
    ['上下装各一份风', { speed: 1, azimuth: -90 }, (g: any, lower: WindState, upper: WindState) => {
      delete g.wind;
      g.lower.wind = lower;
      g.upper.wind = upper;
    }],
  ] as const)('打开网页时把旧设置的短袖换成袖长、补上新衣服的面料参数、把风分给每件衣服，其余原样保留，再跑一遍不变（%s）', async (_, upper, write) => {
    const store = new Store(createInitialState('zh'));
    store.update((s) => {
      setSubject(s, 'upper');
      s.boniness = 0.8;
      s.garment.tuning.shirt.stiffness = 2;
      s.garment.sleeve = 0.75;
      for (const kind of [...KINDS.upper, 'yukata'] as const) s.garment.wind[kind] = { ...upper };
      for (const kind of KINDS.lower) s.garment.wind[kind] = { speed: 4, azimuth: 180 };
    });
    const old = JSON.parse(observeSettings(store, { framing })());
    delete old.shading.seeThrough;
    delete old.garment.full;
    delete old.garment.chosenDetail;
    old.garment.sleeve = 'short';
    delete old.garment.tuning.yukata;
    delete old.garment.tuning.yukataSkirt;
    delete old.garment.tuning.daxiushan;
    write(old.garment, { speed: 4, azimuth: 180 }, upper);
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

  it.each([[1, null], [0.84, 1], [0.5, 0.25], [0.25, 0.25]])('旧设置里的精度 %d 迁移成用户选定的 %s：没调过的跟随设备，中间的换成较近的一档，之后选回最精细也不会被当成没选过', async (detail, chosen) => {
    const store = new Store(createInitialState('zh'));
    const { chosenDetail: _, ...garment } = JSON.parse(observeSettings(store, { framing })()).garment;
    let saved = JSON.stringify({ ...JSON.parse(observeSettings(store, { framing })()), garment: { ...garment, detail } });
    vi.stubGlobal('localStorage', { getItem: () => saved, setItem: (_: string, data: string) => (saved = data) });
    try {
      await migrateStoredData();
      expect(loadSettings('zh').state.garment.chosenDetail).toBe(chosen);
      store.update((s) => (s.garment.chosenDetail = 1));
      saved = observeSettings(store, { framing })();
      await migrateStoredData();
      expect(loadSettings('zh').state.garment.chosenDetail).toBe(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('打开网页时给微调过的旧姿势补上手腕的角度，其余关节不变', async () => {
    const store = new Store(createInitialState('zh'));
    const wrist = (joint: number) => baseName(joint) === 'wrist';
    store.update((s) => setTorsoAngles(s, 'upper', s.garment.upper.angles.map((a, i) => (wrist(TORSO_DOFS[i].joint) ? 0 : i === 0 ? 0.1 : a))));
    const old = JSON.parse(observeSettings(store, { framing })());
    const { pose } = old.garment.upper;
    old.garment.upper.pose = pose.filter((_: number, i: number) => !wrist(TORSO_DOFS[i].joint));
    expect(old.garment.upper.pose.length).toBeLessThan(pose.length);
    let saved = JSON.stringify(old);
    vi.stubGlobal('localStorage', { getItem: () => saved, setItem: (_: string, data: string) => (saved = data) });
    try {
      await migrateStoredData();
      expect(loadSettings('zh').state.garment.upper.angles).toEqual(pose);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('打开网页时把大袖衫调过的软硬换回固定值，其他衣服的不动', async () => {
    const store = new Store(createInitialState('zh'));
    const old = JSON.parse(observeSettings(store, { framing })());
    old.garment.tuning.daxiushan.stiffness = 0.25;
    old.garment.tuning.coat.stiffness = 0.25;
    let saved = JSON.stringify(old);
    vi.stubGlobal('localStorage', { getItem: () => saved, setItem: (_: string, data: string) => (saved = data) });
    try {
      await migrateStoredData();
      const { tuning } = loadSettings('zh').state.garment;
      expect([tuning.daxiushan.stiffness, tuning.coat.stiffness]).toEqual([1, 0.25]);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('打开网页时把归在上装里的大袖衫、浴衣连同姿势搬到套装，上装换回衬衫；这件衣服摆不了的旧姿势换成站姿', async () => {
    const store = new Store(createInitialState('zh'));
    store.update((s) => setSubject(s, 'upper'));
    const open = async (kind: string, pose: string | number[], seat?: string) => {
      const old = JSON.parse(observeSettings(store, { framing })());
      delete old.garment.full;
      Object.assign(old.garment.upper, { kind, pose, seat });
      let saved = JSON.stringify(old);
      vi.stubGlobal('localStorage', { getItem: () => saved, setItem: (_: string, data: string) => (saved = data) });
      try {
        await migrateStoredData();
        const { subject, garment: { upper, full } } = loadSettings('zh').state;
        return { subject, upper: [upper.kind, upper.presetId], full: [full.kind, full.presetId ?? full.angles, full.seat?.id] };
      } finally {
        vi.unstubAllGlobals();
      }
    };
    const outfit = (...full: unknown[]) => ({ subject: 'full', upper: ['shirt', 'stand'], full });
    expect(await open('yukata', 'stand')).toEqual(outfit('yukata', 'standClasped', undefined));
    expect(await open('yukata', 'reach')).toEqual(outfit('yukata', 'reach', undefined));
    expect(await open('daxiushan', 'raise')).toEqual(outfit('daxiushan', 'stand', undefined));
    const tuned = torsoAnglesById('sideSitHands');
    expect(await open('yukata', tuned, 'sideSitHands')).toEqual(outfit('yukata', tuned.map((a) => expect.closeTo(a, 12)), 'sideSitHands'));
    // 没穿套装的，上装原样留着
    expect(await open('coat', 'twist')).toEqual({ subject: 'upper', upper: ['coat', 'twist'], full: ['daxiushan', 'bow', undefined] });
  });

  it('换衣服时，特意选过、新衣服也能摆的姿势留着，否则用它的默认姿势：大袖衫作揖，浴衣双手交叠站立', () => {
    const store = new Store(createInitialState('zh'));
    const wear = (kind: OutfitKind, pose?: string) => {
      store.update((s) => {
        setScene(s, { subject: 'full', kind });
        if (pose) applyTorsoPreset(s, 'full', pose);
      });
      return store.get().garment.full.presetId;
    };
    expect([wear('daxiushan'), wear('yukata'), wear('daxiushan')]).toEqual(['bow', 'standClasped', 'bow']);
    wear('yukata', 'sideSitHands');
    // 坐姿和坐在什么上面都要能存下来
    const reopened = loadSettings('zh', observeSettings(store, { framing })).state.garment.full;
    expect([reopened.presetId, reopened.seat]).toEqual(['sideSitHands', store.get().garment.full.seat]);
    expect(reopened.seat).not.toBeNull();
    expect(wear('daxiushan')).toBe('sideSitHands');
    wear('yukata', 'seizaHands');
    expect([wear('daxiushan'), store.get().garment.full.seat]).toEqual(['bow', null]);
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
      { ...data, garment: { ...data.garment, wind: { ...data.garment.wind, coat: { speed: 99, azimuth: 0 } } } },
      { ...data, garment: { ...data.garment, sleeve: 3 } },
      { ...data, garment: { ...data.garment, chosenDetail: 9 } },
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
