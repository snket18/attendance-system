/* Sessions page: past classes on the left, the chosen one on the right.
   The chosen session is kept in the address (#12), so Back and links work. */

'use strict';

let sessions = [];
let current  = null;     // { session, report, sheet } of the open session
let tab      = 'all';

function when(startedAt) {
  return new Date(startedAt.replace(' ', 'T')).toLocaleString('en-GB',
    { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });
}

const openId = () => Number(location.hash.slice(1)) || null;

/* ── List ───────────────────────────────────────────────────── */
async function loadSessions() {
  try {
    ({ sessions } = await api('/api/sessions'));
    fillFilter($('filter-subject'), 'All subjects', [...new Set(sessions.map(s => s.subject))].sort());
    renderList();
  } catch (err) {
    $('sessions-empty').textContent = err.message;
  }
}

function renderList() {
  const subject = $('filter-subject').value;
  const rows = sessions.filter(s => !subject || s.subject === subject);
  $('session-list').innerHTML = rows.map(s => `
    <li><a href="#${s.id}"${s.id === openId() ? ' aria-current="true"' : ''}>
      <span class="who">
        <span class="name">${escHtml(s.subject)}</span>
        <span class="detail">${escHtml(when(s.started_at))} · ${escHtml(s.teacher)}</span>
      </span>
      <span class="score">${s.attendance_count} of ${s.student_count}
        <span class="detail">${s.ended_at ? 'present' : 'so far'}</span></span>
    </a></li>`).join('');
  $('sessions-empty').classList.toggle('hidden', rows.length > 0);
  $('sessions-empty').textContent = 'No sessions yet. Start one on the Dashboard and it will appear here.';
}

/* ── Details ────────────────────────────────────────────────── */
async function openSession() {
  const id = openId();
  $('sessions-page').classList.toggle('has-detail', id !== null);
  renderList();
  current = null;
  $('detail-content').classList.add('hidden');
  $('detail-empty').classList.remove('hidden');
  $('detail-empty').textContent = id ? 'Loading…' : 'Choose a session to see its attendance.';
  if (!id) return;

  try {
    const data = await api(`/api/sessions/${id}`);
    if (id !== openId()) return;                    // another one was chosen meanwhile
    current = data;
  } catch {
    if (id === openId()) $('detail-empty').textContent = 'This session could not be loaded.';
    return;
  }

  const { session: s, report, sheet } = current;
  tab = 'all';
  $('search').value = '';
  fillFilter($('filter-division'), 'All divisions',
    [...new Set(sheet.map(r => r.division).filter(Boolean))].sort(), d => `Division ${d}`);
  $('detail-title').textContent = `${s.subject} (${s.subject_code})`;
  $('detail-meta').textContent  = `${when(s.started_at)} · ${s.teacher}`;
  const present = sheet.filter(r => r.present).length;
  $('detail-facts').innerHTML = factsHtml(report, `${present} of ${sheet.length}`);
  renderSheet();
  $('detail-empty').classList.add('hidden');
  $('detail-content').classList.remove('hidden');
  $('detail-title').focus();
}

function renderSheet() {
  if (!current) return;
  const division = $('filter-division').value;
  const query = $('search').value.trim().toLowerCase();
  const sheet = current.sheet.filter(r => !division || r.division === division);
  const lists = { all: sheet, present: sheet.filter(r => r.present), absent: sheet.filter(r => !r.present) };
  const rows = lists[tab].filter(r => [r.name, r.roll_no, r.prn].some(v => v.toLowerCase().includes(query)));

  document.querySelectorAll('[data-tab]').forEach(b => {
    const key = b.dataset.tab;
    b.textContent = `${key[0].toUpperCase()}${key.slice(1)} ${lists[key].length}`;
    b.setAttribute('aria-pressed', key === tab);
  });
  $('sheet').innerHTML = rows.map(r => `
    <li>
      <div class="who">
        <div class="name">${escHtml(r.name)}</div>
        <div class="detail">${escHtml([r.roll_no && `Roll ${r.roll_no}`, `PRN ${r.prn}`,
          r.division && `Division ${r.division}`].filter(Boolean).join(' · '))}</div>
      </div>
      <span class="${r.present ? 'is-present' : 'is-absent'}">${r.present
        ? `Present at ${escHtml(r.marked_at.slice(11, 16))}` : 'Absent'}</span>
    </li>`).join('');
  $('sheet-empty').classList.toggle('hidden', rows.length > 0);
  $('sheet-empty').textContent = query ? 'No student matches your search.'
    : tab === 'absent' ? 'Everyone was present.'
    : tab === 'present' ? 'Nobody was marked present.' : 'No students were enrolled for this session.';
}

$('btn-download').addEventListener('click', () => {
  if (!current) return;
  const division = $('filter-division').value;
  download(`/api/sessions/${current.session.id}/attendance.csv` +
           (division ? `?division=${encodeURIComponent(division)}` : ''), 'attendance.csv');
});
document.querySelectorAll('[data-tab]').forEach(b =>
  b.addEventListener('click', () => { tab = b.dataset.tab; renderSheet(); }));
$('search').addEventListener('input', renderSheet);
$('filter-division').addEventListener('change', renderSheet);
$('filter-subject').addEventListener('change', renderList);
$('back').addEventListener('click', e => {
  e.preventDefault();
  history.pushState(null, '', location.pathname);
  openSession();
});
window.addEventListener('hashchange', openSession);
window.addEventListener('popstate', () => { if (!location.hash) openSession(); });

loadSessions();
openSession();
