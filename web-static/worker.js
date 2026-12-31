// Runs the whole pipeline off the main thread so the page never freezes, however long it takes.
import * as E from './engine.js';

const post = (m) => self.postMessage(m);
const STAGES = {
  provenance: ['Provenance', 'File markers (C2PA, AI tags) · EXIF / container tags'],
  video: ['Video analysis', 'Evenly sampled frames · per-frame measurements'],
  classic: ['Classic forensics', 'Edges · noise · FFT · re-save error · 25-tile grids'],
  detectors: ['Trained AI detectors', 'Optional models that run in your browser (models.json)'],
  localization: ['Edit localization', 'Plugin slot (none installed yet)'],
  verdict: ['Verdict', 'Provenance outranks everything'],
};
const PLAN = { image: ['provenance', 'classic', 'detectors', 'localization', 'verdict'], video: ['provenance', 'video', 'classic', 'detectors', 'localization', 'verdict'] };
const progress = (id, message, frac) => post({ type: 'progress', id, message, frac });
const png = (c) => c.convertToBlob({ type: 'image/png' });
const tick = () => new Promise(r => setTimeout(r, 0));

function canvasFromRGBA(rgba, w, h) { const c = new OffscreenCanvas(w, h); c.getContext('2d').putImageData(new ImageData(rgba, w, h), 0, 0); return c; }
async function panel(id, title, tip, canvas) { return { id, title, tip, blob: await png(canvas) }; }

// ---------- sheets and overlays ----------
function gridOverlay(rgba, W, H) {
  const c = canvasFromRGBA(new Uint8ClampedArray(rgba), W, H), x = c.getContext('2d'), tw = W / 5, th = H / 5, fs = Math.max(11, Math.round(W / 40));
  x.strokeStyle = 'rgb(255,40,60)'; x.lineWidth = Math.max(1, W / 300);
  for (let i = 1; i < 5; i++) { x.beginPath(); x.moveTo(i * tw, 0); x.lineTo(i * tw, H); x.moveTo(0, i * th); x.lineTo(W, i * th); x.stroke(); }
  x.font = `bold ${fs}px sans-serif`; x.textBaseline = 'top';
  for (let r = 0; r < 5; r++) for (let cc = 0; cc < 5; cc++) { const label = '#' + (r * 5 + cc + 1); x.fillStyle = 'rgb(120,0,10)'; x.fillRect(cc * tw + 3, r * th + 3, fs * 2.4, fs * 1.4); x.fillStyle = '#fff'; x.fillText(label, cc * tw + 6, r * th + 5); }
  return c;
}
function tileSheet(tiles, T = 120, pad = 4) { // tiles: [{rgba,w,h}] x25
  const S = T * 5 + pad * 6, c = new OffscreenCanvas(S, S), x = c.getContext('2d'); x.fillStyle = '#0e0e10'; x.fillRect(0, 0, S, S);
  x.imageSmoothingEnabled = true; x.font = '12px sans-serif'; x.textBaseline = 'top';
  tiles.forEach((t, i) => {
    const r = Math.floor(i / 5), cc = i % 5, px = pad + cc * (T + pad), py = pad + r * (T + pad);
    x.drawImage(canvasFromRGBA(t.rgba, t.w, t.h), px, py, T, T); x.fillStyle = '#ebebeb'; x.fillText('#' + (i + 1), px + 4, py + 3);
  });
  return c;
}
function grayRGBA(a01) { return E.colorize(a01, 'gray'); }

// ---------- stages ----------
async function readScanBytes(file) {
  const head = 16 << 20, tail = 4 << 20;
  if (file.size <= head + tail) return new Uint8Array(await file.arrayBuffer());
  const a = new Uint8Array(await file.slice(0, head).arrayBuffer()), b = new Uint8Array(await file.slice(file.size - tail).arrayBuffer());
  const o = new Uint8Array(head + tail); o.set(a); o.set(b, head); return o;
}

async function classicStage(rgba, W, H, orig, hasCamera, cropped) {
  progress('classic', 'Measuring edges and grain…', .1);
  const g = E.toGray(rgba, W, H), sob = E.sobel(g, W, H), lap = E.laplace(g, W, H), r = E.resid(g, W, H);
  const ns = E.noiseStats(r, W, H, 8); await tick();
  progress('classic', 'Frequency analysis…', .3);
  const sp = E.spectrum(g, W, H); await tick();
  progress('classic', 'Re-save error…', .45);
  const src = canvasFromRGBA(new Uint8ClampedArray(rgba), W, H);
  const jb = await src.convertToBlob({ type: 'image/jpeg', quality: 0.9 }), bm = await createImageBitmap(jb);
  const c2 = new OffscreenCanvas(W, H), x2 = c2.getContext('2d', { willReadFrequently: true }); x2.drawImage(bm, 0, 0);
  const ela = E.elaDiff(rgba, x2.getImageData(0, 0, W, H).data, W * H), elaCv = E.cellCv(ela, W, H, 8);
  const P = [];
  P.push(await panel('orig', 'Pixels analysed', 'The exact pixels the other panels are built from.' + (cropped ? ' Large image: a native-resolution centre crop is analysed.' : ''), src));
  P.push(await panel('edges', 'Edge map', 'Where brightness changes sharply. Look for melted, doubled or oddly smooth outlines (hair, fingers, text).', canvasFromRGBA(grayRGBA(E.norm01(sob)), W, H)));
  P.push(await panel('detail', 'Fine detail', 'Tiny texture everywhere? Real skin, fabric and leaves are busy. Smooth areas next to over-sharp ones deserve a look.', canvasFromRGBA(E.colorize(E.norm01(lap), 'bone'), W, H)));
  const sd = E.std(r) || 1, nz = new Float32Array(r.length); for (let i = 0; i < r.length; i++) nz[i] = 0.5 + clamp1(r[i] / (4 * sd)) * 0.5;
  P.push(await panel('noise', 'Noise residual', 'The image minus a blurred copy: leftover grain. Real grain looks similar everywhere; patches that differ may be edited; plain gray can be AI or heavy denoising.', canvasFromRGBA(grayRGBA(nz), W, H)));
  P.push(await panel('ela', 'Re-save error (ELA)', 'Re-saves as JPEG and shows what changed. A patch unlike its surroundings can mean an edit. A tampering tool, not an AI detector.', canvasFromRGBA(E.colorize(E.norm01(ela), 'inferno'), W, H)));
  progress('classic', 'Building panels…', .6); await tick();
  const gl = E.gaussian(g, W, H, 1.0), gm = E.sobel(gl, W, H), lg = new Float32Array(gm.length); for (let i = 0; i < lg.length; i++) lg[i] = Math.log1p(gm[i]);
  P.push(await panel('gradmap', 'Color-mapped gradient', 'Edge strength on a purple-to-yellow scale so small differences are easier to see. Look for regions whose texture doesn\'t match the rest.', canvasFromRGBA(E.colorize(E.norm01(lg), 'viridis'), W, H)));
  if (sp) {
    const fc = canvasFromRGBA(E.colorize(sp.disp, 'inferno'), sp.N, sp.N), fx = fc.getContext('2d'); fx.strokeStyle = 'rgb(255,45,85)'; fx.lineWidth = 1.5;
    sp.spikes.slice(0, 40).forEach(p => { fx.beginPath(); fx.arc(p.x + .5, p.y + .5, 5, 0, 7); fx.stroke(); });
    P.push(await panel('fft', 'Frequency map (FFT)', 'Bright center = coarse shapes; outward = fine detail. Grid-like dots (red circles) can hint at resizing or generator patterns. Camera JPEGs make some too.', fc));
  }
  if (ns) {
    const out = new Uint8ClampedArray(rgba), mn = Math.min(...ns.cells), mx = Math.max(...ns.cells), rg = (mx - mn) || 1, cw = W / ns.G, ch = H / ns.G, T = E.LUTS.jet;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const cell = Math.min(ns.G - 1, (y / ch) | 0) * ns.G + Math.min(ns.G - 1, (x / cw) | 0), k = (((ns.cells[cell] - mn) / rg * 255) | 0) * 3, j = (y * W + x) * 4; out[j] = out[j] * .45 + T[k] * .55; out[j + 1] = out[j + 1] * .45 + T[k + 1] * .55; out[j + 2] = out[j + 2] * .45 + T[k + 2] * .55; }
    const gc = canvasFromRGBA(out, W, H), gx = gc.getContext('2d'); gx.strokeStyle = 'rgba(255,255,255,.8)';
    for (let i = 1; i < ns.G; i++) { gx.beginPath(); gx.moveTo(i * cw, 0); gx.lineTo(i * cw, H); gx.moveTo(0, i * ch); gx.lineTo(W, i * ch); gx.stroke(); }
    P.push(await panel('grain', 'Grain grid', 'Each square\'s grain level (blue = quiet, red = busy). Look for a square whose grain doesn\'t match similar areas nearby.', gc));
  }
  if (Math.min(W, H) >= 150) {
    progress('classic', 'Cutting the 25 tiles…', .8); await tick();
    P.push(await panel('grid', '25-tile grid', 'The image cut into 25 numbered squares. The same measurement runs on each so you can compare neighbours.', gridOverlay(rgba, W, H)));
    const tw = Math.floor(W / 5), th = Math.floor(H / 5), sobN = E.norm01(sob), et = [], ft = [];
    let N = 128; while (N > Math.min(tw, th)) N >>= 1;
    for (let rr = 0; rr < 5; rr++) for (let cc = 0; cc < 5; cc++) {
      const t = new Float32Array(tw * th); for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) t[y * tw + x] = sobN[(rr * th + y) * W + cc * tw + x];
      et.push({ rgba: grayRGBA(t), w: tw, h: th });
      if (N >= 32) { const d = E.spectrumCrop(g, W, cc * tw + ((tw - N) >> 1), rr * th + ((th - N) >> 1), N).disp; ft.push({ rgba: E.colorize(d, 'gray'), w: N, h: N }); }
    }
    P.push(await panel('edgetiles', 'Edge tiles #1-#25', 'Edge map of each tile. Tiles of similar content (sky, wall, ground) should behave alike; one that doesn\'t is worth a look.', tileSheet(et)));
    if (ft.length === 25) P.push(await panel('ffttiles', 'Frequency tiles #1-#25', 'Frequency map per tile. Neighbouring tiles of the same material should look alike; an odd ring or lattice in one tile is the clue.', tileSheet(ft)));
  }
  const sig = E.pixelSignals({ W0: orig[0], H0: orig[1], hasCamera, noise: ns, spec: sp, elaCv });
  return { id: 'classic', status: 'done', summary: `${P.length} panels. ${sig.some(s => s.dir !== 'info') ? 'Weak pixel hints only.' : 'No strong pixel-level signal.'}`, signals: sig, panels: P, votes: [], extra: { noise_floor: ns && ns.floor, spikes: sp && sp.count, ela_cv: +elaCv.toFixed(3) } };
}
const clamp1 = v => Math.max(-1, Math.min(1, v));

async function videoStage(frames, meta) {
  const sharp = [], floor = [];
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i], g = E.toGray(f.rgba, f.w, f.h), lap = E.laplace(g, f.w, f.h);
    let m = 0; for (let k = 0; k < lap.length; k++) m += lap[k]; m /= lap.length; let v = 0; for (let k = 0; k < lap.length; k++) v += (lap[k] - m) ** 2;
    sharp.push(v / lap.length); const ns = E.noiseStats(E.resid(g, f.w, f.h), f.w, f.h, 6); floor.push(ns ? ns.floor : 0);
    progress('video', `Measuring frame ${i + 1} of ${frames.length}…`, (i + 1) / frames.length); if (i % 3 === 2) await tick();
  }
  const med = [...floor].sort((a, b) => a - b)[floor.length >> 1], mean = sharp.reduce((a, b) => a + b, 0) / sharp.length, cvS = Math.sqrt(sharp.reduce((a, b) => a + (b - mean) ** 2, 0) / sharp.length) / (mean || 1);
  const sig = [{ dir: 'info', w: 0, title: 'Video facts', text: `${meta.w}x${meta.h}, ${meta.duration.toFixed(1)} s. ${frames.length} frames sampled evenly.`, stage: 'video' }];
  if (med < 0.3) sig.push({ dir: 'ai', w: 0.3, title: 'Very clean frames', text: `Median grain level across sampled frames is ${med.toFixed(2)}. Video compression and AI video both produce clean frames, so this is a very weak hint.`, stage: 'video' });
  else sig.push({ dir: 'info', w: 0, title: 'Grain across frames', text: `Median grain level ${med.toFixed(2)} (0-255 scale), varying ${(cvS * 100).toFixed(0)}% in sharpness between sampled frames. Not distinctive either way.`, stage: 'video' });
  // contact sheet
  const cols = 4, rows = 2, T = 240, portrait = frames[0].h > frames[0].w, cw = portrait ? Math.round(T * 9 / 16) : T, chh = portrait ? T : Math.round(T * 9 / 16);
  const sc = new OffscreenCanvas(cols * cw + (cols + 1) * 4, rows * chh + (rows + 1) * 4), sx = sc.getContext('2d'); sx.fillStyle = '#0e0e10'; sx.fillRect(0, 0, sc.width, sc.height);
  const pick = Array.from({ length: Math.min(frames.length, cols * rows) }, (_, k) => Math.round(k * (frames.length - 1) / Math.max(1, Math.min(frames.length, cols * rows) - 1)));
  pick.forEach((fi, k) => { const r = Math.floor(k / cols), c = k % cols, f = frames[fi]; sx.drawImage(canvasFromRGBA(new Uint8ClampedArray(f.rgba), f.w, f.h), 4 + c * (cw + 4), 4 + r * (chh + 4), cw, chh); });
  // chart
  const W = 720, H = 240, cc = new OffscreenCanvas(W, H), cx = cc.getContext('2d'); cx.fillStyle = '#fafafa'; cx.fillRect(0, 0, W, H); cx.font = '13px sans-serif';
  [['grain', floor, '#d64c3c'], ['sharpness', sharp, '#0b6e4f']].forEach(([name, ys, col], n) => {
    const lo = Math.min(...ys), hi = Math.max(...ys); cx.strokeStyle = col; cx.lineWidth = 2; cx.beginPath();
    ys.forEach((v, i) => { const x = 30 + i * (W - 60) / Math.max(1, ys.length - 1), y = H - 40 - (v - lo) / ((hi - lo) || 1) * (H - 80); i ? cx.lineTo(x, y) : cx.moveTo(x, y); }); cx.stroke();
    cx.fillStyle = col; cx.fillText(name + ' (per sampled frame, each scaled to its own range)', 30, 22 + n * 18);
  });
  cx.fillStyle = '#555'; cx.fillText('start', 30, H - 12); cx.fillText('end', W - 50, H - 12);
  const panels = [await panel('frames', 'Sampled frames', 'Frames spread evenly through the clip. Scrub through them for objects that change shape, text that morphs, or hands and faces that drift.', sc), await panel('temporal', 'Grain and sharpness over time', 'Sudden jumps can be scene cuts or edits. Steady lines are normal. Neither proves anything alone.', cc)];
  return { id: 'video', status: 'done', summary: `${meta.duration.toFixed(1)} s clip, ${frames.length} frames sampled.`, signals: sig, panels, votes: [], extra: { median_floor: +med.toFixed(3) } };
}

// ---------- detectors (optional, in-browser) ----------
const DEFAULT_LIB = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
async function detectorsStage(inputs, useModels) {
  let cfg = { detectors: [] };
  try { const r = await fetch('./models.json', { cache: 'no-store' }); if (r.ok) cfg = await r.json(); } catch (e) { /* no config: no models */ }
  const enabled = (cfg.detectors || []).filter(d => d.enabled);
  if (!enabled.length) return { id: 'detectors', status: 'skipped', summary: 'No AI-detector models are enabled. Provenance and pixel checks still ran. See models.json to enable models.', signals: [], panels: [], votes: [], extra: {} };
  if (!useModels) return { id: 'detectors', status: 'skipped', summary: 'Skipped: the "deeper check" option was off. Tick it to download and run the models (one-time download).', signals: [], panels: [], votes: [], extra: {} };
  const votes = [], errors = [];
  for (const d of enabled) {
    try {
      let ps;
      if (d.kind === 'stub') ps = inputs.map(() => d.value);
      else if (d.kind === 'hf') {
        progress('detectors', `Loading ${d.name} (first time downloads the model)…`, 0);
        const lib = await import(d.library || cfg.library || DEFAULT_LIB), opts = { progress_callback: p => { if (p.status === 'progress' && p.total) progress('detectors', `Downloading ${d.name}: ${Math.round(p.loaded / p.total * 100)}%`, p.loaded / p.total); } };
        let clf; try { clf = await lib.pipeline('image-classification', d.model, { ...opts, device: self.navigator && navigator.gpu ? 'webgpu' : 'wasm' }); } catch (e) { clf = await lib.pipeline('image-classification', d.model, { ...opts, device: 'wasm' }); }
        ps = [];
        for (let i = 0; i < inputs.length; i++) {
          progress('detectors', `${d.name}: image ${i + 1} of ${inputs.length}…`, i / inputs.length);
          const url = URL.createObjectURL(inputs[i]); const out = await clf(url, { top_k: 10 }); URL.revokeObjectURL(url);
          const aiL = (d.ai_labels || []).map(s => s.toLowerCase()); let ai = 0, tot = 0;
          for (const o of out) { const lab = String(o.label).toLowerCase(), isAi = aiL.length ? aiL.includes(lab) : /\b(ai|fake|artificial|synthetic|generated|deepfake|diffusion)\b/.test(lab) && !/\b(real|human|natural|authentic|genuine)\b/.test(lab); if (isAi) ai += o.score; tot += o.score; }
          ps.push(tot ? ai / tot : .5);
        }
      } else continue;
      votes.push({ detector: d.id, name: d.name, p_ai: ps.reduce((a, b) => a + b, 0) / ps.length, weight: d.weight || 1, license: d.license || 'unverified', note: d.note || '', frames: ps.length });
    } catch (e) { errors.push(`${d.name}: ${e.message || e}`); }
  }
  for (const v of votes) v.call = E.callOf(v.p_ai);
  if (!votes.length) return { id: 'detectors', status: 'error', summary: 'Every enabled detector failed to run. ' + errors.join(' | ').slice(0, 300), signals: [], panels: [], votes: [], extra: { errors } };
  const ai = votes.filter(v => v.call === 'ai').length, real = votes.filter(v => v.call === 'real').length;
  return { id: 'detectors', status: 'done', summary: `${ai} of ${votes.length} detectors say AI, ${real} say real.` + (errors.length ? ` ${errors.length} failed to run.` : ''), signals: [], panels: [], votes, extra: { errors } };
}

// ---------- the run ----------
async function run(msg) {
  const t0 = performance.now(), { file, kind, useModels } = msg;
  const info = { kind, bytes: file.size, format: kind === 'video' ? 'video' : (file.type.split('/')[1] || 'image').toUpperCase().replace('JPEG', 'JPEG') };
  post({ type: 'plan', file: info, stages: PLAN[kind].map(id => ({ id, name: STAGES[id][0], tools: STAGES[id][1] })) });
  const all = [], votes = [], ctx = { hasCamera: false, rgba: null, W: 0, H: 0, orig: [0, 0], cropped: false, frames: [], detInputs: [] };
  async function stage(id, fn) {
    post({ type: 'stage_start', id, name: STAGES[id][0] });
    const t = performance.now(); let res;
    try { res = await fn(); } catch (e) { res = { id, status: 'error', summary: `This stage failed: ${e.name}: ${e.message}`.slice(0, 300), signals: [], panels: [], votes: [], extra: {} }; }
    all.push(...res.signals); votes.push(...res.votes);
    post({ type: 'stage_done', id, status: res.status, summary: res.summary, ms: Math.round(performance.now() - t), signals: res.signals, panels: res.panels, votes: res.votes, extra: res.extra });
  }
  await stage('provenance', async () => { const r = E.scanFile(await readScanBytes(file), kind); ctx.hasCamera = r.info.hasCamera; return { id: 'provenance', status: 'done', summary: r.summary, signals: r.signals, panels: [], votes: [], extra: r.info }; });
  if (kind === 'video') {
    ctx.frames = msg.frames.map(f => ({ w: f.w, h: f.h, rgba: new Uint8ClampedArray(f.buf) }));
    await stage('video', async () => ctx.frames.length ? videoStage(ctx.frames, msg.meta) : { id: 'video', status: 'error', summary: "Couldn't decode any frames from this video.", signals: [], panels: [], votes: [], extra: {} });
  }
  await stage('classic', async () => {
    if (kind === 'image') {
      const bmp = await createImageBitmap(file), ow = bmp.width, oh = bmp.height; let sx = 0, sy = 0, sw = ow, sh = oh, cropped = false;
      if (Math.max(ow, oh) > 1600) { sw = Math.min(ow, 1280); sh = Math.min(oh, 1280); sx = (ow - sw) >> 1; sy = (oh - sh) >> 1; cropped = true; }
      const c = new OffscreenCanvas(sw, sh), x = c.getContext('2d', { willReadFrequently: true }); x.fillStyle = '#fff'; x.fillRect(0, 0, sw, sh); x.drawImage(bmp, sx, sy, sw, sh, 0, 0, sw, sh);
      ctx.rgba = x.getImageData(0, 0, sw, sh).data; ctx.W = sw; ctx.H = sh; ctx.orig = [ow, oh]; ctx.cropped = cropped; ctx.detInputs = [await png(c)];
    } else {
      if (!ctx.frames.length) return { id: 'classic', status: 'skipped', summary: 'No decodable frames, so the image checks were skipped.', signals: [], panels: [], votes: [], extra: {} };
      const m = ctx.frames[ctx.frames.length >> 1]; ctx.rgba = m.rgba; ctx.W = m.w; ctx.H = m.h; ctx.orig = [m.w, m.h];
      const step = Math.max(1, Math.floor(ctx.frames.length / 6)); ctx.detInputs = [];
      for (let i = 0; i < ctx.frames.length; i += step) { const f = ctx.frames[i]; ctx.detInputs.push(await png(canvasFromRGBA(new Uint8ClampedArray(f.rgba), f.w, f.h))); }
    }
    return classicStage(ctx.rgba, ctx.W, ctx.H, ctx.orig, ctx.hasCamera, ctx.cropped);
  });
  await stage('detectors', () => detectorsStage(ctx.detInputs, useModels));
  await stage('localization', async () => ({ id: 'localization', status: 'skipped', summary: 'No edit-localization model is installed. This slot is reserved for TruFor-style models once a license is confirmed.', signals: [], panels: [], votes: [], extra: {} }));
  post({ type: 'stage_start', id: 'verdict', name: 'Verdict' });
  const v = E.combine(all, votes, kind);
  post({ type: 'stage_done', id: 'verdict', status: 'done', summary: v.label, ms: 0, signals: [], panels: [], votes: [], extra: {} });
  post({ type: 'verdict', verdict: v, file: info, total_ms: Math.round(performance.now() - t0), dims: `${ctx.orig[0]}x${ctx.orig[1]}`, cropped: ctx.cropped });
}

self.onmessage = (e) => { if (e.data.type === 'analyze') run(e.data).catch(err => post({ type: 'error', message: `Something went wrong: ${err.message || err}` })); };
