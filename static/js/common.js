/* Helpers shared by every page. */

'use strict';

const $ = id => document.getElementById(id);

function escHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

let toastTimer;
function showToast(message, type = '') {
  $('toast').textContent = message;
  $('toast').className = `show ${type}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('show'), 3500);
}

/* Fetch JSON; on failure throw an Error carrying the server's message. */
async function api(url, options) {
  let response, data;
  try {
    response = await fetch(url, options);
    data = await response.json();
  } catch {
    throw new Error('The server did not respond. Check that the app is running.');
  }
  if (!response.ok || data.status === 'error') throw new Error(data.msg || 'Something went wrong.');
  return data;
}

function duration(sec) {
  return sec == null ? 'Still running' : sec < 60 ? `${sec} s` : `${Math.round(sec / 60)} min`;
}

const percent = v => v == null ? '—' : `${Math.round(v)}%`;

/* Focus, phone and mood summary of a session report. */
function factsHtml(r, presentText) {
  const facts = [['Present', presentText], ['Duration', duration(r.session_duration_sec)]];
  if (!r.error) {
    facts.push(['Average focus', percent(r.focus.mean)],
               ['Focused / distracted', `${percent(r.focus.pct_focused)} / ${percent(r.focus.pct_distracted)}`],
               ['Lowest / highest focus', `${percent(r.focus.min)} / ${percent(r.focus.max)}`],
               ['Phone alerts', `${r.phone.alerts} (${percent(r.phone.pct_time)} of the time)`],
               ['Drowsy moments', r.drowsiness_alerts],
               ['Average / peak boredom', `${percent(r.boredom.mean * 100)} / ${percent(r.boredom.max * 100)}`]);
  }
  const moods = Object.entries(r.emotion?.distribution ?? {}).sort((a, b) => b[1] - a[1])
    .map(([mood, share]) => `${mood} ${percent(share)}`).join(', ');
  return `
    <dl class="facts">${facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${escHtml(v)}</dd></div>`).join('')}</dl>
    ${r.error ? `<p class="muted">${escHtml(r.error)}</p>` : ''}
    ${moods ? `<p class="muted">Mood: ${escHtml(moods)}</p>` : ''}
  `;
}

/* Save a file the server generates, or show why it could not. */
async function download(url, fallbackName, method = 'GET') {
  try {
    const response = await fetch(url, { method });
    if (!response.ok) throw new Error((await response.json()).msg);
    const name = /filename="?([^";]+)/.exec(response.headers.get('Content-Disposition') ?? '')?.[1] ?? fallbackName;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(await response.blob());
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
    showToast(`Downloaded ${name}`);
  } catch (err) {
    document.querySelector('dialog[open]')?.close();   // it would cover the message
    showToast(err.message || 'Download failed.', 'error');
  }
}

/* Fill a filter with its options; it stays hidden when there is nothing to choose. */
function fillFilter(select, allLabel, values, label = v => v) {
  const chosen = select.value;
  select.innerHTML = `<option value="">${allLabel}</option>` +
    values.map(v => `<option value="${escHtml(v)}">${escHtml(label(v))}</option>`).join('');
  select.value = values.includes(chosen) ? chosen : '';
  select.classList.toggle('hidden', values.length < 2);
}

/* Send JSON with POST or PUT. */
function send(url, method, body) {
  return api(url, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
}

/* A dialog holding one form, used to add and to edit.
   save(values) and remove() do the work; if they throw, the message is shown
   in the form, which stays open. */
function formDialog(dialog, { onClose = () => {} } = {}) {
  const form = dialog.querySelector('form');
  const error = dialog.querySelector('.form-error');
  let actions = {};

  async function run(action) {
    const buttons = form.querySelectorAll('.form-actions button');
    error.textContent = '';
    buttons.forEach(b => { b.disabled = true; });
    try {
      await action();
      dialog.close();
    } catch (err) {
      error.textContent = err.message;
    } finally {
      buttons.forEach(b => { b.disabled = false; });
    }
  }
  form.addEventListener('submit', e => {
    e.preventDefault();
    const values = Object.fromEntries([...new FormData(form)].map(([k, v]) => [k, v.trim()]));
    run(() => actions.save(values));
  });
  form.querySelector('[data-delete]').addEventListener('click', () => {
    if (confirm(actions.confirmDelete)) run(actions.remove);
  });
  form.querySelector('[data-cancel]').addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', onClose);

  return {
    form,
    showError(message) { error.textContent = message; },
    open(title, values, nextActions) {
      actions = nextActions;
      form.reset();
      error.textContent = '';
      dialog.querySelector('h2').textContent = title;
      for (const [name, value] of Object.entries(values)) {
        if (form.elements[name]) form.elements[name].value = value ?? '';
      }
      form.querySelector('[data-delete]').classList.toggle('hidden', !actions.remove);
      dialog.showModal();
    },
  };
}
