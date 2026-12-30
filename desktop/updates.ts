import type { Messages } from '../src/i18n';
import { h } from '../src/ui/controls';
import { apk, releases, repository } from './version';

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
export function createUpdateCheck(current: string, notify: (latest: string) => void) {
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
      // GitHub can take over 10 seconds from some networks. The check runs in the background, so it can wait.
      const response = await fetch(LATEST, {
        credentials: 'omit', referrerPolicy: 'no-referrer', redirect: 'error', signal: AbortSignal.timeout(30_000),
      });
      if (!response.ok) return;
      const release = await response.json();
      const latest = /^v(\d+\.\d+\.\d+)$/.exec(release.tag_name)?.[1];
      if (!latest || release.draft !== false || release.prerelease !== false) return;

      const reminder = JSON.parse(localStorage.getItem(REMINDER) ?? 'null');
      const snoozed = reminder?.version === latest && now < reminder.until;
      if (newer(current, latest) && !snoozed) {
        notify(latest);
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

// A short message instead of a dialog, so it never interrupts drawing.
function showUpdate(latest: string, labels: Messages['update']) {
  // The native navigation handler opens external HTTPS links in the browser. Android has one package, so its
  // link downloads the update. The desktop has several, so its link opens the release to choose from.
  const view = window.handrefFiles
    ? h('a', { href: apk(latest) }, labels.download)
    : h('a', { href: releases + '/tag/v' + latest }, labels.view);
  const message = h('div', { class: 'update-message', role: 'status' }, labels.available + ' v' + latest, view);
  document.querySelector('#viewport')!.append(message);
  setTimeout(() => message.remove(), 6000);
}

export function watchForUpdates(current: string, labels: () => Messages['update']): void {
  const run = createUpdateCheck(current, (latest) => showUpdate(latest, labels()));
  function check() {
    if (navigator.onLine && !document.hidden) void run();
  }
  window.addEventListener('focus', check);
  window.addEventListener('online', check);
  check();
}
