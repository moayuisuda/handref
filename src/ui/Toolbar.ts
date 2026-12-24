import { icon } from './icons';
import { tr, type Messages } from '../i18n';
import { setFineTuning, shownHalf, type AppState, type Store } from '../state';
import { button, h, showWhen, toggleButton } from './controls';

type ViewId = keyof Messages['views'];

/** 工具栏上的视角，顺序即按钮顺序：手的四个方向（掌心、手背、两侧）；人台的四个方向（正面、背面、左右侧） */
const HAND_VIEWS = ['palm', 'back', 'thumb', 'pinky'] as const satisfies readonly ViewId[];
const TORSO_VIEWS = ['torso-front', 'torso-back', 'torso-left', 'torso-right'] as const satisfies readonly ViewId[];

/** 画面底部的快捷栏：人台的关节微调开关 + 当前主体的四个方向的视角 + 截图 */
export function createToolbar(store: Store<AppState>, onView: (id: string) => void, onCapture: () => void): HTMLElement {
  const isGarment = (s: Readonly<AppState>) => shownHalf(s) !== null;
  const views = (ids: readonly ViewId[], shown: (s: Readonly<AppState>) => boolean) =>
    ids.map((id) => showWhen(store, button(store, tr((m) => m.views[id]), () => onView(id), 'tool'), shown));
  const fineTune = toggleButton(store, tr((m) => m.garment.fineTune), { get: (s) => s.garment.fineTuning, set: setFineTuning }, 'tool');
  fineTune.prepend(icon('adjust'));
  const capture = button(store, { icon: 'camera', label: tr((m) => m.capture) }, onCapture, 'tool capture');
  const onlyGarment = <E extends HTMLElement>(el: E) => showWhen(store, el, isGarment);
  return h(
    'nav',
    { class: 'toolbar' },
    onlyGarment(fineTune),
    onlyGarment(h('span', { class: 'toolbar-sep' })),
    ...views(HAND_VIEWS, (s) => !isGarment(s)),
    ...views(TORSO_VIEWS, isGarment),
    h('span', { class: 'toolbar-sep' }),
    capture,
  );
}
