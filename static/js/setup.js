/* Setup page: weekly timetable, teachers and subjects. */

'use strict';

const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
const data = { teacher: [], subject: [], slot: [] };

const KINDS = {
  teacher: { url: '/api/teachers',  title: 'teacher', name: t => t.name },
  subject: { url: '/api/subjects',  title: 'subject', name: s => s.name },
  slot:    { url: '/api/timetable', title: 'class',
             name: s => `${s.subject}, ${s.day_of_week} ${s.start_time}` },
};
const dialogs = {};
for (const kind of Object.keys(KINDS)) dialogs[kind] = formDialog($(`${kind}-dialog`));

async function loadAll() {
  try {
    const [t, s, w] = await Promise.all(Object.values(KINDS).map(k => api(k.url)));
    data.teacher = t.teachers;
    data.subject = s.subjects;
    data.slot    = w.timetable.sort((a, b) => a.start_time.localeCompare(b.start_time));
  } catch (err) {
    ['week-empty', 'teacher-empty', 'subject-empty'].forEach(id => { $(id).textContent = err.message; });
    return;
  }
  renderWeek();
  renderRows('teacher', t => [t.department, t.email], 'No teachers yet.');
  renderRows('subject', s => [s.code], 'No subjects yet.');
}

function renderRows(kind, details, empty) {
  $(`${kind}-list`).innerHTML = data[kind].map(item => `
    <li>
      <div class="who">
        <div class="name">${escHtml(item.name)}</div>
        <div class="detail">${escHtml(details(item).filter(Boolean).join(' · '))}</div>
      </div>
      <button class="btn" data-edit="${kind}" data-id="${item.id}" aria-label="Edit ${escHtml(item.name)}">Edit</button>
    </li>`).join('');
  $(`${kind}-empty`).classList.toggle('hidden', data[kind].length > 0);
  $(`${kind}-empty`).textContent = empty;
}

function renderWeek() {
  const today = DAYS[(new Date().getDay() + 6) % 7];
  const days = DAYS.filter(d => d !== 'Sunday' || data.slot.some(s => s.day_of_week === d));
  $('week').style.setProperty('--days', days.length);
  $('week').innerHTML = days.map(day => {
    const slots = data.slot.filter(s => s.day_of_week === day);
    return `<div class="day${slots.length ? '' : ' free'}">
      <h3${day === today ? ' class="today"' : ''}>${day}</h3>
      ${slots.map(s => `
        <button class="slot" data-edit="slot" data-id="${s.id}">
          <span class="detail">${escHtml(s.start_time)}–${escHtml(s.end_time)}</span>
          <span class="name">${escHtml(s.subject)}</span>
          <span class="detail">${escHtml([s.teacher, /^\d/.test(s.room) ? `Room ${s.room}` : s.room].filter(Boolean).join(' · '))}</span>
        </button>`).join('') || '<p class="muted">No classes</p>'}
    </div>`;
  }).join('');
  $('week').classList.toggle('hidden', data.slot.length === 0);
  $('week-empty').classList.toggle('hidden', data.slot.length > 0);
  $('week-empty').textContent = data.teacher.length && data.subject.length
    ? 'No classes yet. Once added, the Dashboard picks the right one by time.'
    : 'Add a teacher and a subject first, then add your classes here.';
  document.querySelector('[data-add="slot"]').disabled = !(data.teacher.length && data.subject.length);
}

function openItem(kind, item) {
  const { url, title, name } = KINDS[kind];
  if (kind === 'slot') {
    const { subject_id, teacher_id, day_of_week } = dialogs.slot.form.elements;
    subject_id.replaceChildren(...data.subject.map(s => new Option(`${s.name} (${s.code})`, s.id)));
    teacher_id.replaceChildren(...data.teacher.map(t => new Option(t.name, t.id)));
    day_of_week.replaceChildren(...DAYS.map(d => new Option(d)));
  }
  const defaults = kind === 'slot' ? { start_time: '09:00', end_time: '10:00' } : {};

  dialogs[kind].open(`${item ? 'Edit' : 'Add'} ${title}`, item ?? defaults, {
    save: async values => {
      for (const key of ['subject_id', 'teacher_id']) if (key in values) values[key] = +values[key];
      await send(item ? `${url}/${item.id}` : url, item ? 'PUT' : 'POST', values);
      showToast('Saved.');
      loadAll();
    },
    remove: item && (async () => {
      await api(`${url}/${item.id}`, { method: 'DELETE' });
      showToast(`${name(item)} deleted.`);
      loadAll();
    }),
    confirmDelete: item && `Delete ${name(item)}?`,
  });
}

document.querySelector('main').addEventListener('click', e => {
  const button = e.target.closest('[data-add], [data-edit]');
  if (!button) return;
  const kind = button.dataset.add ?? button.dataset.edit;
  openItem(kind, data[kind].find(item => item.id === +button.dataset.id));
});

loadAll();
