// Page logic for the browser edition. The heavy work happens in worker.js; this thread only draws.
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const MAX_FRAMES = 24, MAX_SIDE = 720, MAX_VIDEO_MB = 1000, MAX_IMAGE_MB = 100;
let worker = null, panelsAll = [], sigAll = [], urls = [], run = 0;

function reset() {
  run++; panelsAll = []; sigAll = [];
  if (worker) { worker.terminate(); worker = null; }
  ['hero', 'votesCard', 'evCard', 'panelCard'].forEach(i => $('#' + i).hidden = true);
  ['#stages', '#votes', '#evs', '#panels', '#vcard'].forEach(s => $(s).innerHTML = '');
  urls.forEach(u => URL.revokeObjectURL(u)); urls = [];
}
const pill = (cls, txt) => `<span class="pill ${cls || ''}">${esc(txt)}</span>`;
const stageRow = (s, i) => `<div class="stage" id="st-${s.id}"><div class="num">${i + 1}</div><div class="name"><b>${esc(s.name)}</b><span class="small mut">${esc(s.tools)}</span></div><div class="res mut">Waiting…</div><span class="pill" data-pill>Queued</span></div>`;
function badge(ev) {
  if (ev.status === 'skipped') return ['', 'Skipped'];
  if (ev.status === 'error') return ['ai', 'Error'];
  const sg = ev.signals || [];
  if (sg.some(s => s.strong)) return ['ai', 'AI evidence'];
  if (ev.votes && ev.votes.length) { const a = ev.votes.filter(v => v.call === 'ai').length; return [a * 2 > ev.votes.length ? 'ai' : a === 0 ? 'real' : '', a + ' of ' + ev.votes.length + ' say AI']; }
  const net = sg.reduce((a, s) => a + s.w, 0);
  return net >= 0.5 ? ['ai', 'Weak AI hint'] : net <= -0.3 ? ['real', 'Hints real'] : ['', 'Neutral'];
}
function addEvidence(list) {
  list.forEach(s => { sigAll.push(s); const tag = s.dir === 'ai' ? (s.strong ? 'Strong: AI' : 'Hints AI') : s.dir === 'real' ? 'Hints real' : 'Info';
    $('#evs').insertAdjacentHTML('beforeend', `<div class="ev ${s.dir}"><span class="tag">${tag}</span><b>${esc(s.title)}</b><p>${esc(s.text)}</p></div>`); });
  if (sigAll.length) $('#evCard').hidden = false;
}
function addPanels(list) {
  list.forEach(p => { panelsAll.push(p); const u = URL.createObjectURL(p.blob); urls.push(u);
    const f = document.createElement('figure');
    f.innerHTML = `<img alt="${esc(p.title)}" src="${u}"><figcaption><b>${esc(p.title)}</b>${esc(p.tip)}</figcaption>`;
    f.addEventListener('click', () => { $('#lb img').src = u; $('#lb').classList.add('on'); });
    $('#panels').appendChild(f); });
  if (panelsAll.length) $('#panelCard').hidden = false;
}
function addVotes(list) {
  list.forEach(v => { const col = v.call === 'ai' ? 'var(--ai)' : v.call === 'real' ? 'var(--real)' : '#9a98ad';
    $('#votes').insertAdjacentHTML('beforeend', `<div class="vote"><div class="vn"><b>${esc(v.name)}</b><div class="small mut">${esc(v.note || '')} · license: ${esc(v.license)}${v.frames > 1 ? ' · ' + v.frames + ' frames averaged' : ''}</div></div><div class="bar"><div style="width:${Math.round(v.p_ai * 100)}%;background:${col}"></div></div><div class="sc" style="color:${col}">${Math.round(v.p_ai * 100)} · ${v.call === 'ai' ? 'says AI' : v.call === 'real' ? 'says real' : 'unsure'}</div></div>`); });
  if (list.length) $('#votesCard').hidden = false;
}
function showVerdict(m) {
  const v = m.verdict; $('#hero').hidden = false;
  const cls = v.call === 'ai' ? 'ai' : v.call === 'real' ? 'real' : '';
  let h = `<div class="eyebrow">Overall verdict</div><div class="vlabel ${cls}">${esc(v.label)}</div><p style="margin:0;color:var(--mut)">${esc(v.sub)}</p>`;
  h += `<div><div class="meter"><i style="left:${v.pos * 100}%"></i></div><div class="meterlab"><span>looks real</span><span>looks AI</span></div></div>`;
  h += `<div class="chips"><div class="chip ai"><b>${v.ai_votes}</b>detectors say AI</div><div class="chip real"><b>${v.real_votes}</b>say real</div><div class="chip"><b>${v.strong ? '1+' : '0'}</b>provenance tags</div></div>`;
  (v.notes || []).forEach(n => h += `<div class="notice">${esc(n)}</div>`);
  $('#vcard').innerHTML = h; $('#fstat').textContent = (m.total_ms / 1000).toFixed(1) + ' s'; $('#fmeta').textContent += ' · ' + m.dims;
}
function handle(ev, my) {
  if (my !== run) return;
  if (ev.type === 'error') { $('#stages').innerHTML = `<div class="notice">${esc(ev.message)}</div>`; $('#fstat').textContent = ''; return; }
  if (ev.type === 'plan') { $('#stages').innerHTML = ev.stages.map(stageRow).join(''); $('#fmeta').textContent = (ev.file.kind === 'video' ? 'Video' : ev.file.format) + ' · ' + (ev.file.bytes / 1048576).toFixed(2) + ' MB'; return; }
  if (ev.type === 'stage_start') { const r = $('#st-' + ev.id); if (r) { r.className = 'stage run'; r.querySelector('.res').textContent = 'Running…'; r.querySelector('[data-pill]').textContent = 'Running'; } return; }
  if (ev.type === 'progress') { const r = $('#st-' + ev.id); if (r) r.querySelector('.res').textContent = ev.message; return; }
  if (ev.type === 'stage_done') {
    const r = $('#st-' + ev.id);
    if (r) { r.className = 'stage done'; const res = r.querySelector('.res'); res.textContent = ev.summary; res.classList.remove('mut'); const b = ev.id === 'verdict' ? ['', 'Done'] : badge(ev), p = r.querySelector('[data-pill]'); p.className = 'pill ' + b[0]; p.textContent = b[1]; }
    addEvidence(ev.signals || []); addVotes(ev.votes || []); addPanels(ev.panels || []); return;
  }
  if (ev.type === 'verdict') showVerdict(ev);
}

// ---- video: the browser's own player seeks to evenly spaced moments and we copy each frame ----
async function extractFrames(file, my) {
  const url = URL.createObjectURL(file), v = document.createElement('video');
  v.muted = true; v.playsInline = true; v.preload = 'auto'; v.src = url;
  try {
    await new Promise((res, rej) => { v.onloadeddata = res; v.onerror = () => rej(new Error("Your browser can't play this video format. Try an MP4 (H.264) or WebM file, or another browser.")); });
    if (!isFinite(v.duration) || v.duration <= 0) throw new Error("Couldn't read this video's length.");
    const s = Math.min(1, MAX_SIDE / Math.max(v.videoWidth, v.videoHeight)), w = Math.round(v.videoWidth * s), h = Math.round(v.videoHeight * s);
    const c = document.createElement('canvas'); c.width = w; c.height = h; const x = c.getContext('2d', { willReadFrequently: true }), frames = [];
    const n = Math.max(3, Math.min(MAX_FRAMES, Math.floor(v.duration * 4)));
    for (let i = 0; i < n; i++) {
      if (my !== run) return null;
      $('#fstat').textContent = `Reading frame ${i + 1} of ${n}…`;
      v.currentTime = Math.min(v.duration - 0.05, (i + 0.5) / n * v.duration);
      await new Promise((res, rej) => { const t = setTimeout(() => rej(new Error('The video stopped responding while seeking.')), 15000); v.onseeked = () => { clearTimeout(t); res(); }; });
      x.drawImage(v, 0, 0, w, h); frames.push({ w, h, buf: x.getImageData(0, 0, w, h).data.buffer });
    }
    return { frames, meta: { w: v.videoWidth, h: v.videoHeight, duration: v.duration } };
  } finally { URL.revokeObjectURL(url); }
}

async function analyse(file) {
  reset(); const my = run;
  const isVid = (file.type || '').startsWith('video/'), isImg = (file.type || '').startsWith('image/');
  if (!isVid && !isImg) { alert('That doesn\'t look like an image or video file.'); return; }
  if (isImg && file.size > MAX_IMAGE_MB << 20) { alert(`Images over ${MAX_IMAGE_MB} MB are too big for the browser edition.`); return; }
  if (isVid && file.size > MAX_VIDEO_MB << 20) { alert(`Videos over ${MAX_VIDEO_MB} MB are too big for the browser edition.`); return; }
  $('#dropSec').hidden = true; $('#work').hidden = false;
  $('#fname').textContent = file.name; $('#fmeta').textContent = ''; $('#fstat').textContent = 'Starting…';
  $('#ext').textContent = (file.name.split('.').pop() || 'FILE').slice(0, 4).toUpperCase();
  const pu = URL.createObjectURL(file); urls.push(pu);
  $('#preview').innerHTML = isVid ? `<video controls muted playsinline src="${pu}"></video>` : `<img alt="Your upload" src="${pu}">`;
  $('#hero').hidden = false; $('#vcard').innerHTML = '<div class="eyebrow">Overall verdict</div><div class="vlabel" style="color:var(--mut)">Working…</div>';
  const msg = { type: 'analyze', file, kind: isVid ? 'video' : 'image', useModels: $('#deep').checked };
  const transfer = [];
  try {
    if (isVid) { const r = await extractFrames(file, my); if (!r) return; msg.frames = r.frames; msg.meta = r.meta; r.frames.forEach(f => transfer.push(f.buf)); }
    $('#fstat').textContent = 'Analysing…';
    worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = e => handle(e.data, my);
    worker.onerror = e => handle({ type: 'error', message: 'The analysis worker failed to start: ' + (e.message || 'unknown error') }, my);
    worker.postMessage(msg, transfer);
  } catch (e) { if (my === run) { $('#fstat').textContent = ''; $('#vcard').innerHTML = `<div class="notice">${esc(e.message || 'Something went wrong.')}</div>`; } }
}

// ---- wiring ----
const drop = $('#drop'), fin = $('#file');
drop.addEventListener('click', () => fin.click());
drop.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fin.click(); } });
fin.addEventListener('change', () => { if (fin.files[0]) analyse(fin.files[0]); });
['dragenter', 'dragover'].forEach(t => window.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(t => window.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('over'); }));
window.addEventListener('drop', e => { if (!$('#dropSec').hidden && e.dataTransfer.files[0]) analyse(e.dataTransfer.files[0]); });
window.addEventListener('paste', e => { if ($('#dropSec').hidden) return; const f = [...(e.clipboardData ? e.clipboardData.files : [])][0]; if (f) analyse(f); });
$('#again').addEventListener('click', () => { reset(); $('#work').hidden = true; $('#dropSec').hidden = false; fin.value = ''; });
$('#lb').addEventListener('click', () => $('#lb').classList.remove('on'));
document.addEventListener('keydown', e => { if (e.key === 'Escape') $('#lb').classList.remove('on'); });
// show the "deeper check" option only if models.json has something enabled
fetch('./models.json', { cache: 'no-store' }).then(r => r.ok ? r.json() : null).then(c => { if (c && (c.detectors || []).some(d => d.enabled)) $('#deepRow').style.display = 'flex'; }).catch(() => {});
