import { MESSAGES, type Locale } from '../i18n';
import type { ArchiveAction } from '../garment/clothArchive';
import type { GarmentKind } from '../garment/garments';
import { h } from './controls';

/** 原生模态框负责限制焦点、Esc 取消和关闭后把焦点还给工具按钮。 */
export function chooseClothArchive(locale: Locale, action: ArchiveAction, kind: GarmentKind, names: string[]): Promise<string | null> {
  const m = MESSAGES[locale].garment;
  const labels = m.archiveDialog;
  const title = h('h2', { id: 'cloth-dialog-title' }, m[action], h('span', {}, m.kinds[kind]));
  const dialog = h('dialog', { class: 'app-dialog cloth-dialog', 'aria-labelledby': title.id });
  const cancel = h('button', { type: 'button', class: 'button' }, labels.cancel);
  const actions = h('footer', {}, cancel);
  const form = h('form', {}, title);
  cancel.onclick = () => dialog.close();

  if (action === 'save') {
    const input = h('input', { type: 'text', autocomplete: 'off', maxlength: '64', required: '', autofocus: '' });
    const submit = h('button', { type: 'submit', class: 'button primary' }, labels.save);
    const warning = h('p', { role: 'status' });
    const existing = new Set(names);
    let number = 1;
    while (existing.has(`${m.kinds[kind]} ${number}`)) number++;
    input.value = `${m.kinds[kind]} ${number}`;
    input.onfocus = () => input.select();
    input.oninput = () => {
      const name = input.value.trim();
      const duplicate = existing.has(name);
      submit.disabled = !name;
      submit.textContent = duplicate ? labels.overwrite : labels.save;
      warning.textContent = duplicate ? labels.duplicate : '';
    };
    form.onsubmit = (event) => {
      event.preventDefault();
      const name = input.value.trim();
      if (name) dialog.close(name);
    };
    form.append(h('label', {}, labels.name, input), warning);
    actions.append(submit);
  } else if (names.length) {
    const list = h('div', { class: 'cloth-saves' });
    for (const name of names.sort((a, b) => a.localeCompare(b, locale, { numeric: true }))) {
      const item = h('button', { type: 'button', class: 'button' }, name);
      item.onclick = () => dialog.close(name);
      list.append(item);
    }
    form.append(list);
  } else {
    form.append(h('p', {}, m.archive.empty));
  }

  form.append(actions);
  dialog.append(form);
  document.body.append(dialog);
  return new Promise((resolve) => {
    dialog.onclose = () => {
      dialog.remove();
      resolve(dialog.returnValue || null);
    };
    dialog.showModal();
  });
}
