import { MESSAGES } from '../src/i18n';
import { HandTracker } from '../src/tracking/HandTracker';

// Observe messages from the production worker without changing the frame data.
async function garmentFrames() {
  const menu = document.querySelector('header select');
  const results = [];
  const post = Worker.prototype.postMessage;
  for (const subject of ['upper', 'lower']) {
    report('opening ' + subject);
    const task = Promise.withResolvers();
    Worker.prototype.postMessage = function (message, ...args) {
      if (message.type === 'dress') {
        Worker.prototype.postMessage = post;
        let initial;
        const observe = ({ data }) => {
          if (data.id !== message.id) return;
          if (data.type === 'unavailable') task.reject(new Error(JSON.stringify(data.failure)));
          if (data.type === 'dressed') {
            initial = (data.restored ?? data.frame).particles.slice();
            // A previous run can reopen a frozen autosave. Redrape it through the UI.
            if (data.restored) {
              report('redraping restored ' + subject);
              const button = [...document.querySelectorAll('button')].find(b => b.textContent === MESSAGES.en.garment.redress);
              button.click();
            }
          }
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
    report(subject + ' simulated');
  }
  return results;
}

const report = message => { document.title = 'test:' + message; };
const wait = async (read, description) => {
  const deadline = performance.now() + 45000;
  while (performance.now() < deadline) {
    const value = read();
    if (value) return value;
    await new Promise(resolve => setTimeout(resolve, 100));
  }
  throw Error(description + ': ' + document.body.innerText.slice(0, 200));
};

async function check() {
  if (!isSecureContext || !navigator.gpu) throw Error('WebGPU unavailable');
  const saving = window.testPhase === 'save';
  const menu = await wait(() => document.querySelector('header select'), 'Menu');
  document.querySelector('.locale-switch [lang="en"]').click();
  const subject = saving ? 'hands' : 'lower';
  report('opening ' + subject);
  if (menu.value !== subject) {
    menu.value = subject;
    menu.dispatchEvent(new Event('change'));
  }
  await wait(() => document.querySelector('#viewport:not(.loading):not(.switching) canvas'), 'Scene');
  const { saved, loaded } = MESSAGES.en.garment.archive;
  const status = () => document.querySelector('.cloth-status').textContent;
  if (saving) {
    report('Hand model ready');
    const tracker = new HandTracker(() => {}, error => { throw error; });
    await tracker.prepare(() => {});
    report('MediaPipe detected the test hand');
    const results = await garmentFrames();
    report(JSON.stringify(results));
    await wait(() => !document.querySelector('#viewport.switching, #viewport.loading'), 'Lower garment');
    document.querySelector('.capture').click();
    document.querySelectorAll('.cloth-tools button')[1].click();
    const input = await wait(() => document.querySelector('.cloth-dialog input'), 'Save dialog');
    input.value = 'Offline test';
    input.form.requestSubmit();
    if (await wait(status, 'Save') !== saved) throw Error(status());
  } else {
    document.querySelectorAll('.cloth-tools button')[2].click();
    const save = await wait(() => document.querySelector('.cloth-saves button'), 'Saved poses after restart');
    if (save.textContent !== 'Offline test') throw Error(save.textContent);
    save.click();
    if (await wait(status, 'Load') !== loaded) throw Error(status());
  }
  report('passed');
}

addEventListener('unhandledrejection', event => report('failed: ' + event.reason));
addEventListener('error', event => report('failed: ' + event.message));

check().catch(error => report('failed: ' + error));
