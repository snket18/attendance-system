/* Students page: the class list, and one form to add or edit a student. */

'use strict';

const MAX_PHOTOS = 10;
let students = [];
let photos   = [];       // new photos taken in the form, as base64 JPEGs

/* ── List ───────────────────────────────────────────────────── */
async function loadStudents() {
  try {
    ({ students } = await api('/enrolled_students'));
  } catch (err) {
    $('list-empty').textContent = err.message;
    return;
  }
  students.sort((a, b) => a.division.localeCompare(b.division)
    || a.roll_no.localeCompare(b.roll_no, undefined, { numeric: true }) || a.name.localeCompare(b.name));
  fillFilter($('filter-division'), 'All divisions',
    [...new Set(students.map(s => s.division).filter(Boolean))].sort(), d => `Division ${d}`);
  renderStudents();
}

function renderStudents() {
  const division = $('filter-division').value;
  const query = $('search').value.trim().toLowerCase();
  const rows = students.filter(s => (!division || s.division === division)
    && [s.name, s.roll_no, s.prn].some(v => v.toLowerCase().includes(query)));

  $('students-title').textContent = students.length ? `Students (${students.length})` : 'Students';
  $('tools').classList.toggle('hidden', students.length === 0);
  $('student-list').innerHTML = rows.map(s => `
    <li>
      ${s.photo ? `<img class="face" src="${escHtml(s.photo)}" alt="" loading="lazy" />`
                : '<span class="face" aria-hidden="true"></span>'}
      <div class="who">
        <div class="name">${escHtml(s.name)}</div>
        <div class="detail">${escHtml([s.roll_no && `Roll ${s.roll_no}`, `PRN ${s.prn}`,
          s.division && `Division ${s.division}`].filter(Boolean).join(' · '))}</div>
        ${s.photo_count ? '' : '<div class="warn">No photos, so the camera cannot recognise them</div>'}
      </div>
      <button class="btn" data-prn="${escHtml(s.prn)}" aria-label="Edit ${escHtml(s.name)}">Edit</button>
    </li>`).join('');
  $('list-empty').classList.toggle('hidden', rows.length > 0);
  $('list-empty').textContent = students.length ? 'No student matches your search.'
    : 'No students yet. Add the first one to start taking attendance.';
}

/* ── Photos in the form ─────────────────────────────────────── */
function showCamera(on) {
  $('camera-box').classList.toggle('hidden', !on);
  if (on) $('preview').src = `/video_feed?${Date.now()}`;
  else $('preview').removeAttribute('src');          // stops the video download
}

function renderPhotos() {
  $('shots').innerHTML = photos.map((jpg, i) => `
    <div><img src="data:image/jpeg;base64,${jpg}" alt="Photo ${i + 1}" />
      <button type="button" data-remove="${i}" aria-label="Remove photo ${i + 1}">Remove</button></div>`).join('');
  $('btn-capture').disabled = photos.length >= MAX_PHOTOS;
  $('photo-hint').textContent = photos.length
    ? `${photos.length} taken. 4 or 5 works well.`
    : 'Take 4 or 5 photos, turning the head slightly each time. Only this student should be in view.';
}

$('btn-capture').addEventListener('click', async () => {
  $('btn-capture').disabled = true;
  editor.showError('');
  try {
    photos.push((await api('/enroll_capture', { method: 'POST' })).image);
  } catch (err) {
    editor.showError(err.message);
  }
  renderPhotos();
});
$('shots').addEventListener('click', e => {
  if (e.target.dataset.remove === undefined) return;
  photos.splice(+e.target.dataset.remove, 1);
  renderPhotos();
});
$('btn-retake').addEventListener('click', () => {
  $('btn-retake').classList.add('hidden');
  showCamera(true);
});

/* ── Add and edit ───────────────────────────────────────────── */
const editor = formDialog($('student-dialog'), { onClose: () => showCamera(false) });

function openStudent(student) {
  photos = [];
  renderPhotos();
  editor.form.elements.prn.readOnly = Boolean(student);
  $('btn-retake').classList.toggle('hidden', !student?.photo_count);
  $('btn-retake').textContent = `Replace ${student?.photo_count} saved photo${student?.photo_count === 1 ? '' : 's'}`;
  showCamera(!student?.photo_count);
  editor.open(student ? 'Edit student' : 'Add student', student ?? {}, student ? {
    save: values => updateStudent(student, values),
    remove: () => deleteStudent(student),
    confirmDelete: `Delete ${student.name} and their photos? This can't be undone. Past attendance is kept.`,
  } : { save: addStudent });
}

const savePhotos = values => send('/enroll_save', 'POST', { ...values, images: photos, replace: true });

async function addStudent(values) {
  const taken = students.find(s => s.prn === values.prn);
  if (taken) throw new Error(`PRN ${values.prn} already belongs to ${taken.name}.`);
  if (!photos.length) throw new Error('Take at least one photo first.');
  await savePhotos(values);
  showToast(`${values.name} added.`);
  loadStudents();
}

async function updateStudent(student, values) {
  await send(`/api/students/${encodeURIComponent(student.prn)}`, 'PUT', values);
  if (photos.length) await savePhotos(values);
  showToast(`${values.name} saved.`);
  loadStudents();
}

async function deleteStudent(student) {
  await api(`/api/students/${encodeURIComponent(student.prn)}`, { method: 'DELETE' });
  showToast(`${student.name} deleted.`);
  loadStudents();
}

$('btn-add').addEventListener('click', () => openStudent(null));
$('student-list').addEventListener('click', e => {
  const prn = e.target.closest('button[data-prn]')?.dataset.prn;
  if (prn) openStudent(students.find(s => s.prn === prn));
});
$('search').addEventListener('input', renderStudents);
$('filter-division').addEventListener('change', renderStudents);

loadStudents();
