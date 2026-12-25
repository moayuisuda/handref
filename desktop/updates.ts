import type { Messages } from '../src/i18n';
import { h } from '../src/ui/controls';
import { releases, repository } from './version';

const DAY = 24 * 60 * 60 * 1000;
const CHECKED = 'handref.update.checked';
const REMINDER = 'handref.update.reminder';
const LATEST = 'https://api.github.com/repos/' + repository + '/releases/latest';

function newer(current: string, latest: string): boolean {
  const installed = current.split('.').map(Number);
  const candidate = latest.split('.').map(Number);
  const i = candidate.findIndex((part, i) => part !== installed[i]);
  return i >= 0 && candidate[i] > installed[i];
}

// A failed request must not block the next launch. Throttle repeated focus events
// in memory, but persist successful checks and reminders across restarts.
export function createUpdateCheck(current: string, notify: (latest: string) => boolean) {
  let retryAt = 0;
  let checking = false;
  return async () => {
    const now = Date.now();
    if (checking || now < retryAt) return;
    checking = true;
    try {
      const checked = Number(localStorage.getItem(CHECKED));
      if (checked <= now && now - checked < DAY) return;
      retryAt = now + 60 * 60 * 1000;
      const response = await fetch(LATEST, {
        credentials: 'omit', referrerPolicy: 'no-referrer', redirect: 'error', signal: AbortSignal.timeout(5000),
      });
      if (!response.ok) return;
      const release = await response.json();
      const latest = /^v(\d+\.\d+\.\d+)$/.exec(release.tag_name)?.[1];
      if (!latest || release.draft !== false || release.prerelease !== false) return;

      const reminder = JSON.parse(localStorage.getItem(REMINDER) ?? 'null');
      const snoozed = reminder?.version === latest && now < reminder.until;
      if (newer(current, latest) && !snoozed) {
        if (!notify(latest)) return;
        localStorage.setItem(REMINDER, JSON.stringify({ version: latest, until: now + 7 * DAY }));
      }
      localStorage.setItem(CHECKED, String(now));
    } catch {
      // Offline sessions and unavailable storage must not interrupt the viewer.
    } finally {
      checking = false;
    }
  };
}

function promptUpdate(current: string, latest: string, labels: Messages['update']) {
  const title = h('h2', { id: 'update-title' }, labels.title);
  const later = h('button', { class: 'button', autofocus: '' }, labels.later);
  const view = h('button', { class: 'button primary' }, labels.view);
  const dialog = h('dialog', { class: 'app-dialog', 'aria-labelledby': title.id },
    title, h('p', {}, labels.current + ' v' + current + ' → v' + latest), h('footer', {}, later, view));
  later.onclick = () => dialog.close();
  view.onclick = () => {
    dialog.close();
    // The native navigation handler opens external HTTPS links in the browser.
    location.href = releases + '/tag/v' + latest;
  };
  dialog.onclose = () => dialog.remove();
  document.body.append(dialog);
  dialog.showModal();
}

export function watchForUpdates(current: string, labels: () => Messages['update']): void {
  const available = () => !document.hidden && !document.querySelector('dialog[open]');
  const run = createUpdateCheck(current, (latest) => {
    // The user may have opened a save dialog while the request was in flight.
    if (!available()) return false;
    promptUpdate(current, latest, labels());
    return true;
  });
  function check() {
    if (navigator.onLine && available()) void run();
  }
  window.addEventListener('focus', check);
  window.addEventListener('online', check);
  check();
}
