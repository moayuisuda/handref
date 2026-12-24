// Run the real application in Electron with an isolated profile and no network.
import { app, session } from 'electron';
import { once } from 'node:events';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert/strict';

const profile = mkdtempSync(join(tmpdir(), 'handref-test-'));
app.setPath('userData', profile);
app.on('quit', () => rmSync(profile, { recursive: true, force: true }));
app.on('web-contents-created', (_, contents) => {
  contents.on('console-message', (event) => console.log(event.message));
});

// HandTracker calls getUserMedia only after the real MediaPipe runtime has
// detected landmarks in the bundled test image. Stop at that boundary.
async function trackerSelfTest() {
  const button = document.querySelector('button.primary[aria-busy]');
  const result = Promise.withResolvers();
  navigator.mediaDevices.getUserMedia = async () => {
    result.resolve();
    throw new DOMException('Camera disabled during test', 'NotAllowedError');
  };
  const error = document.querySelector('.camera-error');
  const observer = new MutationObserver(() => {
    if (error.textContent) result.reject(new Error(error.textContent));
  });
  observer.observe(error, { childList: true });
  button.click();
  await result.promise;
  observer.disconnect();
}

// Observe messages from the production worker without changing the frame data.
async function garmentFrames() {
  const menu = document.querySelector('header select');
  const results = [];
  const post = Worker.prototype.postMessage;
  for (const subject of ['upper', 'lower']) {
    const task = Promise.withResolvers();
    Worker.prototype.postMessage = function (message, ...args) {
      if (message.type === 'dress') {
        Worker.prototype.postMessage = post;
        let initial;
        const observe = ({ data }) => {
          if (data.id !== message.id) return;
          if (data.type === 'unavailable') task.reject(new Error(JSON.stringify(data.failure)));
          if (data.type === 'dressed') initial = data.frame.particles.slice();
          if (data.type !== 'stepped' || !data.frame) return;
          const particles = data.frame.particles;
          if (!particles.length || !particles.every(Number.isFinite)) task.reject(new Error('Invalid particles'));
          if (initial && particles.some((value, i) => value !== initial[i])) {
            this.removeEventListener('message', observe);
            task.resolve(particles.length / 3);
          }
        };
        this.addEventListener('message', observe);
      }
      return post.call(this, message, ...args);
    };
    menu.value = subject;
    menu.dispatchEvent(new Event('change'));
    results.push([subject, await task.promise]);
  }
  return results;
}

const timeout = setTimeout(() => { console.error('Desktop check timed out'); app.exit(1); }, 60000);
app.whenReady().then(async () => {
  session.defaultSession.enableNetworkEmulation({ offline: true });
  const created = once(app, 'browser-window-created');
  await import('./main.mjs');
  const [, win] = await created;
  const view = win.webContents;
  if (view.isLoading()) await once(view, 'did-finish-load');
  assert.equal(await view.executeJavaScript('isSecureContext && !!navigator.gpu && typeof require === "undefined"'), true);
  await view.executeJavaScript(`new Promise(resolve => {
    const ready = () => document.querySelector('#viewport:not(.switching) canvas') ? resolve(true) : requestAnimationFrame(ready);
    ready();
  })`);
  await view.executeJavaScript(`(${trackerSelfTest})()`);
  console.log('MediaPipe detected the test hand without camera capture');
  console.log('Moving particles', await view.executeJavaScript(`(${garmentFrames})()`));
  await view.executeJavaScript(`new Promise(resolve => {
    const [, save] = document.querySelectorAll('.cloth-tools button');
    save.click();
    const submit = () => {
      const input = document.querySelector('.cloth-dialog input');
      if (!input) return requestAnimationFrame(submit);
      input.value = 'Offline test';
      input.form.requestSubmit();
      const done = () => document.querySelector('.cloth-status').textContent ? resolve() : requestAnimationFrame(done);
      done();
    };
    submit();
  })`);
  console.log('Submitted named save');
  // Open the same garment in a fresh document and check the app's own save list.
  await view.loadURL(new URL('/?subject=lower', view.getURL()).href);
  const name = await view.executeJavaScript(`new Promise(resolve => {
    const load = () => {
      const [, , open] = document.querySelectorAll('.cloth-tools button');
      if (!open || document.querySelector('#viewport.switching, #viewport.loading')) return requestAnimationFrame(load);
      console.log('Reading saves');
      open.click();
      const item = () => {
        const button = document.querySelector('.cloth-saves button');
        if (button) resolve(button.textContent);
        else requestAnimationFrame(item);
      };
      item();
    };
    load();
  })`);
  assert.equal(name, 'Offline test');
  console.log('Named save survived navigation');
  console.log('Desktop check passed');
  clearTimeout(timeout);
  app.exit(0);
}).catch((err) => {
  console.error(err);
  app.exit(1);
});
