/* Smart Classroom dashboard.
   /data_stream (SSE) drives the camera status, engagement and running session;
   /attendance_live is polled for the present and absent lists. */

'use strict';

/* ── Attendance ─────────────────────────────────────────────── */
let roster     = { students: [], enrolled: [], has_session: false };
let tab        = 'present';
let division   = '';
let latestPoll = 0;      // answers that arrive out of order are ignored
let drawn      = '';     // what the list shows now, to avoid needless redraws

async function loadAttendance() {
  const poll = ++latestPoll;
  try {
    const data = await api('/attendance_live');
    if (poll !== latestPoll) return;
    roster = data;
    renderAttendance();
  } catch (err) {
    console.warn('[attendance]', err.message);
  }
}

function renderAttendance() {
  const enrolled = new Map(roster.enrolled.map(s => [s.prn, s]));
  const divisions = [...new Set(roster.enrolled.map(s => s.division).filter(Boolean))].sort();
  if (!divisions.includes(division)) division = '';

  const inDivision = s => !division || enrolled.get(s.prn)?.division === division;
  const presentPrns = new Set(roster.students.map(s => s.prn));
  const lists = {
    present: roster.students.filter(inDivision)
      .sort((a, b) => b.marked_at.localeCompare(a.marked_at)),       // newest first
    absent: roster.enrolled.filter(s => inDivision(s) && !presentPrns.has(s.prn))
      .sort((a, b) => a.roll_no.localeCompare(b.roll_no, undefined, { numeric: true })),
  };
  const query = $('search').value.trim().toLowerCase();
  const rows = lists[tab].filter(s =>
    [s.name, s.roll_no, s.prn].some(v => (v ?? '').toLowerCase().includes(query)));

  const state = JSON.stringify([rows, lists.present.length, lists.absent.length, divisions,
                                division, tab, query, roster.has_session, session?.id]);
  if (state === drawn) return;
  drawn = state;

  const { has_session: hasSession } = roster;
  const total = lists.present.length + lists.absent.length;
  $('attendance-count').textContent = hasSession ? `${lists.present.length} of ${total} present` : 'Attendance';
  $('attendance-tools').classList.toggle('hidden', !hasSession);
  $('btn-report').classList.toggle('hidden', !hasSession);
  $('tab-present').textContent = `Present ${lists.present.length}`;
  $('tab-absent').textContent  = `Absent ${lists.absent.length}`;
  $('tab-present').setAttribute('aria-pressed', tab === 'present');
  $('tab-absent').setAttribute('aria-pressed', tab === 'absent');

  $('sel-division').classList.toggle('hidden', !hasSession || divisions.length < 2);
  $('sel-division').innerHTML = '<option value="">All divisions</option>' +
    divisions.map(d => `<option value="${escHtml(d)}">Division ${escHtml(d)}</option>`).join('');
  $('sel-division').value = division;

  $('student-list').innerHTML = hasSession ? rows.map(studentRow).join('') : '';
  $('list-empty').classList.toggle('hidden', hasSession && rows.length > 0);
  $('list-empty').textContent = emptyText(hasSession, query);
}

function studentRow(s) {
  const details = [s.roll_no && `Roll ${s.roll_no}`, `PRN ${s.prn}`,
                   s.marked_at && `at ${s.marked_at.split(' ')[1].slice(0, 5)}`];
  const action = tab === 'present' ? 'Remove' : 'Mark present';
  return `<li>
    <div class="who">
      <div class="name">${escHtml(s.name)}</div>
      <div class="detail">${escHtml(details.filter(Boolean).join(' · '))}</div>
    </div>
    ${session ? `<button class="btn" data-prn="${escHtml(s.prn)}" data-name="${escHtml(s.name)}"
        aria-label="${action}: ${escHtml(s.name)}">${action}</button>` : ''}
  </li>`;
}

function emptyText(hasSession, query) {
  if (!roster.enrolled.length && !roster.students.length) return 'No students yet. Add them on the Students page.';
  if (!hasSession) return 'Start a session to take attendance.';
  if (query) return 'No student matches your search.';
  if (tab === 'absent') return 'Everyone is present.';
  return session ? 'Nobody recognised yet. Students appear here as the camera sees them.'
                 : 'Nobody was marked present.';
}

$('student-list').addEventListener('click', async e => {
  const button = e.target.closest('button[data-prn]');
  if (!button) return;
  const { prn, name } = button.dataset;
  const remove = tab === 'present';
  button.disabled = true;
  try {
    await api(`/api/attendance/${encodeURIComponent(prn)}`, { method: remove ? 'DELETE' : 'PUT' });
    showToast(remove ? `${name} removed. The camera won't mark them again this session.`
                     : `${name} marked present.`);
  } catch (err) {
    button.disabled = false;
    showToast(err.message, 'error');
  }
  loadAttendance();
});

for (const name of ['present', 'absent']) {
  $(`tab-${name}`).addEventListener('click', () => { tab = name; renderAttendance(); });
}
$('search').addEventListener('input', renderAttendance);
$('sel-division').addEventListener('change', e => { division = e.target.value; renderAttendance(); });

/* ── Session ────────────────────────────────────────────────── */
let session    = null;   // running session as reported by the server, or null
let clockStart = 0;
let slotId     = null;   // timetable slot that was suggested
let userPicked = false;

const selTeacher = $('sel-teacher');
const selSubject = $('sel-subject');
const selectedText = sel => sel.selectedOptions[0]?.textContent ?? '';

/* Sync the page with the server's session, so refreshes and other tabs agree. */
function applySession(next) {
  const changed = (next?.id ?? null) !== (session?.id ?? null);
  session = next;
  if (next) clockStart = Date.now() - next.elapsed_sec * 1000;
  if (!changed) return;
  if (next) {
    clearChart();
    tab = 'present';
    $('search').value = '';
  }
  showSession();
  renderAttendance();
  loadAttendance();
}

function showSession() {
  $('session-setup').classList.toggle('hidden', session !== null);
  $('session-running').classList.toggle('hidden', session === null);
  if (session) {
    selTeacher.value = session.teacher_id;
    selSubject.value = session.subject_id;
    $('session-title').textContent   = selectedText(selSubject);
    $('session-teacher').textContent = selectedText(selTeacher);
  }
  tickClock();
}

function tickClock() {
  if (!session) return;
  const s = Math.max(0, Math.floor((Date.now() - clockStart) / 1000));
  $('session-clock').textContent = [s / 3600, s / 60 % 60, s % 60]
    .map(n => String(Math.floor(n)).padStart(2, '0')).join(':');
}

async function loadChoices() {
  try {
    const [{ teachers }, { subjects }] = await Promise.all([api('/api/teachers'), api('/api/subjects')]);
    teachers.forEach(t => selTeacher.add(new Option(t.name, t.id)));
    subjects.forEach(s => selSubject.add(new Option(`${s.name} (${s.code})`, s.id)));
    showSession();
    suggestFromTimetable();
  } catch (err) {
    showToast(err.message, 'error');
  }
}

/* Preselect the class scheduled right now, unless the teacher already chose one. */
async function suggestFromTimetable() {
  if (session || userPicked) return;
  try {
    const { slot } = await api('/api/timetable/current');
    if (session || userPicked || !slot || slot.id === slotId) return;
    selTeacher.value = slot.teacher_id;
    selSubject.value = slot.subject_id;
    slotId = slot.id;
    showToast(`From your timetable: ${slot.subject}, ${slot.start_time}–${slot.end_time}`);
  } catch (err) {
    console.warn('[timetable]', err.message);
  }
}

[selTeacher, selSubject].forEach(sel => sel.addEventListener('change', () => { userPicked = true; }));

$('btn-session-start').addEventListener('click', async () => {
  if (!selTeacher.value || !selSubject.value) {
    showToast('Choose a teacher and a subject first.', 'error');
    return;
  }
  try {
    const data = await api('/api/session/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ teacher_id: +selTeacher.value, subject_id: +selSubject.value, timetable_id: slotId }),
    });
    applySession({ id: data.session_id, teacher_id: data.teacher_id, subject_id: data.subject_id, elapsed_sec: 0 });
  } catch (err) { showToast(err.message, 'error'); }
});

$('btn-session-end').addEventListener('click', async () => {
  if (!confirm('End this session? Attendance is saved.')) return;
  try {
    await api('/api/session/end', { method: 'POST' });
    applySession(null);
    userPicked = false;
    showToast('Session ended and saved.');
  } catch (err) { showToast(err.message, 'error'); }
});

/* ── Camera status and engagement ───────────────────────────── */
const MAX_POINTS = 60;
let chart = null;        // stays null if Chart.js could not be downloaded
let lastPoint = 0;

function createChart() {
  if (!window.Chart) return;
  const css = getComputedStyle(document.documentElement);
  const muted = css.getPropertyValue('--txt-muted');
  const font = { family: css.getPropertyValue('--font-sans'), size: 12 };
  chart = new Chart($('focus-chart'), {
    type: 'line',
    data: { labels: [], datasets: [{ data: [], borderColor: css.getPropertyValue('--accent'),
                                     borderWidth: 2, pointRadius: 0, pointHitRadius: 12, tension: 0.3 }] },
    options: {
      maintainAspectRatio: false,
      animation: false,
      plugins: { legend: { display: false }, tooltip: { displayColors: false,
        callbacks: { label: c => `Focus ${c.parsed.y.toFixed(0)}%` } } },
      scales: {
        x: { ticks: { color: muted, font, maxTicksLimit: 5, maxRotation: 0 }, grid: { display: false } },
        y: { min: 0, max: 100, ticks: { color: muted, font, stepSize: 50, callback: v => `${v}%` },
             grid: { color: css.getPropertyValue('--border') }, border: { display: false } },
      },
    },
  });
}

function addPoint(focus) {
  if (!chart || Date.now() - lastPoint < 2000) return;
  lastPoint = Date.now();
  const { labels, datasets: [{ data }] } = chart.data;
  labels.push(new Date().toTimeString().slice(0, 8));
  data.push(focus);
  if (labels.length > MAX_POINTS) { labels.shift(); data.shift(); }
  chart.update();
}

function clearChart() {
  if (!chart) return;
  chart.data.labels = [];
  chart.data.datasets[0].data = [];
  chart.update();
}

const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
let phoneSeen = false;

/* Only touch the page when the text changes, so screen readers aren't spammed. */
function setText(id, text) {
  if ($(id).textContent !== text) $(id).textContent = text;
}

function applyMetrics(m) {
  applySession(m.session ?? null);

  const inView = m.people_in_view ?? 0;
  setText('camera-text', inView ? `${plural(inView, 'person', 'people')} in view`
    : m.status === 'Face Hidden' ? 'Someone is here, but their face is hidden'
    : 'No one in view');

  const phones = m.phone_alerts ?? 0;
  $('phone-text').classList.toggle('hidden', !phones);
  setText('phone-text', phones ? `${plural(phones, 'phone', 'phones')} in use` : '');
  if (phones && !phoneSeen) showToast(`${plural(phones, 'phone', 'phones')} spotted.`, 'error');
  phoneSeen = phones > 0;

  // Focus is measured only on faces close enough to the camera.
  const measured = m.face_count ?? 0;
  setText('val-focus', measured ? `${Math.round(m.focus_score)}%` : '—');
  setText('engagement-note', measured
    ? `Average focus of ${plural(measured, 'student', 'students')} near the camera. ` +
      `Mood: ${m.emotion.toLowerCase()}, boredom ${Math.round(m.boredom * 100)}%. Rough estimates.`
    : inView ? 'Students are too far away to measure focus.' : 'No faces to measure.');
  if (measured) addPoint(m.focus_score);
}

function connectStream() {
  const stream = new EventSource('/data_stream');
  stream.addEventListener('metrics', e => applyMetrics(JSON.parse(e.data)));
  stream.onerror = () => {
    stream.close();
    setText('camera-text', 'Connection lost. Trying again…');
    setTimeout(() => {
      connectStream();
      $('video-stream').src = `/video_feed?${Date.now()}`;
    }, 3000);
  };
}

/* ── Session report ─────────────────────────────────────────── */
const dialog = $('dialog');

function reportHtml(r) {
  if (!r.attendance) return `<p>${escHtml(r.error)}</p>`;
  const { students, total_present: present } = r.attendance;
  return `${factsHtml(r, present)}
    <table>
      <thead><tr><th>Student</th><th>PRN</th><th>Marked at</th></tr></thead>
      <tbody>${students.map(s => `<tr><td>${escHtml(s.name)}</td><td>${escHtml(s.prn)}</td>
        <td>${escHtml(s.marked_at.split(' ')[1])}</td></tr>`).join('')
        || '<tr><td colspan="3">Nobody was marked present.</td></tr>'}</tbody>
    </table>`;
}

$('btn-report').addEventListener('click', async () => {
  $('dialog-body').innerHTML = '<p class="muted">Loading…</p>';
  dialog.showModal();
  try { $('dialog-body').innerHTML = reportHtml(await api('/session_report')); }
  catch (err) { $('dialog-body').innerHTML = `<p>${escHtml(err.message)}</p>`; }
});

$('dialog-close').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', e => { if (e.target === dialog) dialog.close(); });
$('btn-export').addEventListener('click',   () => download('/export_session', 'session.csv', 'POST'));
$('btn-export-r').addEventListener('click', () => download('/export_report', 'report.json', 'POST'));

$('btn-reset').addEventListener('click', async () => {
  if (!confirm('Clear the live view? A running session is ended and saved first.')) return;
  dialog.close();
  try {
    await api('/reset_session', { method: 'POST' });
    applySession(null);
    clearChart();
    loadAttendance();
    showToast('Live view cleared.');
  } catch (err) { showToast(err.message, 'error'); }
});

/* ── Start ──────────────────────────────────────────────────── */
createChart();
loadChoices();
loadAttendance();
connectStream();
setInterval(loadAttendance, 3000);
setInterval(tickClock, 1000);
setInterval(suggestFromTimetable, 60000);
