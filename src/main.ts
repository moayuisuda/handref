import { watchForUpdates } from '../desktop/updates';
import { SubjectModels } from './app/SubjectModels';
import { App } from './app/App';
import { FreezeTimer } from './app/FreezeTimer';
import { TrackingRecorder } from './tracking/TrackingRecorder';
import { languages, MESSAGES, applyLocale, errorText, initialLocale, tr, type LocalizedText } from './i18n';
import { migrateStoredData } from './migrate';
import { loadSettings, persistSettings } from './settings';
import { Store, SUBJECTS, setSubject, type AppState, type Subject } from './state';
import { button, h, watch } from './ui/controls';
import { clothNotice } from './ui/ClothNotice';
import { createCountdown } from './ui/Countdown';
import { clothTools, mountTopBar } from './ui/TopBar';
import { createPanel } from './ui/Panel';
import { createToolbar } from './ui/Toolbar';
import './style.css';

// 关于页链接可以指定界面语言和场景。切换场景时重新取景，保留各自的姿势和服装。
const entry = new URL(location.href);
void migrateStoredData();
const saved = loadSettings(initialLocale());
const { state } = saved;
const subject = SUBJECTS.find((id) => id === entry.searchParams.get('subject'));
const framing = subject && subject !== state.subject ? null : saved.framing;
if (subject) {
  setSubject(state, subject);
  entry.searchParams.delete('subject');
  history.replaceState(history.state, '', entry);
}
const store = new Store(state);
// 手动选择仅跟随当前链接，直接重新访问首页时仍自动识别。
store.subscribe(({ locale }, prev) => {
  if (locale === prev.locale) return;
  const url = new URL(location.href);
  url.searchParams.set('lang', locale);
  history.replaceState(history.state, '', url);
});

const viewport = document.querySelector<HTMLElement>('#viewport')!;
const loading = document.querySelector<HTMLElement>('#loading')!;
const models = new SubjectModels();
const initial = state.subject;
let panel: HTMLElement | undefined;
let requested: Subject | null = null;
let failure: Error | null = null;
let reloadRequired = false;
let slow: number | undefined;
const message = h('span');
const retry = button(store, tr((m) => m.app.retry), () => {
  if (reloadRequired) location.reload();
  else if (requested) void choose(requested);
});

function showStatus() {
  const s = store.get();
  const m = MESSAGES[s.locale];
  const hands = (requested ?? s.subject) === 'hands';
  message.textContent = failure ? m.app.loadFailed(errorText(failure, m)) : hands ? m.app.loading : m.garment.dressing;
  loading.classList.toggle('failed', !!failure);
  viewport.classList.toggle('switching', !!requested);
  if (panel) panel.inert = !!requested;
}

watch(store, (s) => {
  const m = MESSAGES[s.locale];
  applyLocale(s.locale);
  const about = document.querySelector<HTMLAnchorElement>('#about-link')!;
  about.textContent = m.app.about;
  about.href = languages[s.locale].about + `?lang=${s.locale}`;
});
store.subscribe((s, prev) => { if (s.locale !== prev.locale) showStatus(); });
mountTopBar(store, document.querySelector<HTMLElement>('.top-bar')!, choose);
loading.replaceChildren(message, retry);
window.dispatchEvent(new Event('handref:ready'));
void choose(initial);
if (window.handrefVersion) watchForUpdates(window.handrefVersion, () => MESSAGES[store.get().locale].update);

// 模型就绪才提交选择，下载失败时不会保存错误的主体和上一场景的镜头。
async function choose(next: Subject) {
  if (reloadRequired) return;
  requested = next;
  failure = null;
  if (next !== 'hands' && state.source === 'camera') store.update((s) => (s.source = 'preset'));
  showStatus();
  window.clearTimeout(slow);
  retry.hidden = true;
  slow = window.setTimeout(() => { retry.hidden = false; }, 15000);
  let ready = false;
  try {
    ready = await models.prepare(next);
    if (!ready || requested !== next) return;
    if (state.subject !== next) store.update((s) => setSubject(s, next));
    panel ??= start();
    requested = null;
    retry.hidden = true;
  } catch (error) {
    failure = error instanceof Error ? error : new Error(String(error));
    // 下载可独立重试。渲染器初始化失败时不能把已挂载的控件再挂载一次。
    reloadRequired = ready;
    retry.hidden = false;
    console.error(error);
  }
  window.clearTimeout(slow);
  showStatus();
}

function start() {
  // 摄像头出错的原因：文字按显示时的语言生成，切换语言时重新生成
  const cameraError = h('p', { class: 'camera-error', role: 'alert' });
  let error: LocalizedText | null = null;
  const renderError = () => (cameraError.textContent = error?.(MESSAGES[store.get().locale]) ?? '');
  store.subscribe((s, prev) => s.locale !== prev.locale && renderError());
  const showError = (next: LocalizedText | null) => {
    error = next;
    renderError();
  };
  // 网址带 ?record 时记录追踪数据并显示导出按钮（复现追踪问题用）
  const recorder = entry.searchParams.has('record') ? new TrackingRecorder() : null;
  const app = new App(viewport, store, models, showError, recorder);

  const toolbar = createToolbar(
    store,
    (id) => app.view(id),
    () => app.capture(),
  );

  const freeze = (draft: AppState) => app.freeze(draft);
  const freezeTimer = new FreezeTimer(store, freeze);

  viewport.append(
    app.poseHandles.element,
    createCountdown(store),
    clothTools(store, (action) => app.archiveCloth(action)),
    clothNotice(store, () => app.redress()),
    h('div', { class: 'viewport-tools' }, app.preview.element, toolbar),
  );
  const panel = createPanel(
    store,
    {
      toggleCamera: () => void app.toggleCamera(),
      pressFreeze: () => freezeTimer.press(),
      freeze,
      redress: () => app.redress(),
      exportTracking: recorder ? () => app.exportTracking() : null,
    },
    cameraError,
  );
  document.querySelector('#app')!.append(panel);
  app.start(toolbar, state.subject === initial ? framing : null);
  persistSettings(store, app.rig);
  return panel;
}
