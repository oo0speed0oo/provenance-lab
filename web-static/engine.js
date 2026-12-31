// Provenance Lab, browser edition: the measurement engine. No DOM, no network. Runs in a Web Worker or Node.
// Mirrors the Python edition (plab/). Verdict rules are identical.
export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// ---------------- pixels ----------------
export function toGray(d, W, H) {
  const g = new Float32Array(W * H);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = 0.299 * d[j] + 0.587 * d[j + 1] + 0.114 * d[j + 2];
  return g;
}
export function box3(g, W, H) {
  const t = new Float32Array(W * H), o = new Float32Array(W * H);
  for (let y = 0; y < H; y++) { const r = y * W; for (let x = 0; x < W; x++) t[r + x] = (g[r + Math.max(0, x - 1)] + g[r + x] + g[r + Math.min(W - 1, x + 1)]) / 3; }
  for (let y = 0; y < H; y++) {
    const y0 = Math.max(0, y - 1) * W, y1 = y * W, y2 = Math.min(H - 1, y + 1) * W;
    for (let x = 0; x < W; x++) o[y1 + x] = (t[y0 + x] + t[y1 + x] + t[y2 + x]) / 3;
  }
  return o;
}
export function gaussian(g, W, H, sigma) {
  const R = Math.max(1, Math.ceil(sigma * 3)), k = new Float32Array(2 * R + 1); let s = 0;
  for (let i = -R; i <= R; i++) { k[i + R] = Math.exp(-(i * i) / (2 * sigma * sigma)); s += k[i + R]; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  const t = new Float32Array(W * H), o = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let a = 0; for (let i = -R; i <= R; i++) a += k[i + R] * g[y * W + clamp(x + i, 0, W - 1)]; t[y * W + x] = a; }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let a = 0; for (let i = -R; i <= R; i++) a += k[i + R] * t[clamp(y + i, 0, H - 1) * W + x]; o[y * W + x] = a; }
  return o;
}
export function sobel(g, W, H) {
  const o = new Float32Array(W * H);
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
    const i = y * W + x;
    const gx = -g[i - W - 1] + g[i - W + 1] - 2 * g[i - 1] + 2 * g[i + 1] - g[i + W - 1] + g[i + W + 1];
    const gy = -g[i - W - 1] - 2 * g[i - W] - g[i - W + 1] + g[i + W - 1] + 2 * g[i + W] + g[i + W + 1];
    o[i] = Math.hypot(gx, gy);
  }
  return o;
}
export function laplace(g, W, H) {
  const o = new Float32Array(W * H);
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const i = y * W + x; o[i] = Math.abs(4 * g[i] - g[i - 1] - g[i + 1] - g[i - W] - g[i + W]); }
  return o;
}
export function resid(g, W, H) { const b = box3(g, W, H), r = new Float32Array(g.length); for (let i = 0; i < r.length; i++) r[i] = g[i] - b[i]; return r; }
export function std(a) { let m = 0; for (let i = 0; i < a.length; i++) m += a[i]; m /= a.length; let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - m) ** 2; return Math.sqrt(s / a.length); }
export function percentile(arr, p) {
  let max = 0; for (let i = 0; i < arr.length; i++) if (arr[i] > max) max = arr[i];
  if (max <= 0) return 1;
  const B = 4096, h = new Uint32Array(B), sc = (B - 1) / max;
  for (let i = 0; i < arr.length; i++) h[(arr[i] * sc) | 0]++;
  const target = arr.length * p; let c = 0;
  for (let i = 0; i < B; i++) { c += h[i]; if (c >= target) return (i + 1) / sc; }
  return max;
}
export function norm01(a, p = 0.995) { const m = percentile(a, p) || 1, o = new Float32Array(a.length); for (let i = 0; i < a.length; i++) o[i] = Math.min(1, a[i] / m); return o; }

// ---------------- FFT ----------------
export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang), half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < half; k++) {
        const a = i + k, b = a + half, tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        const ncr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = ncr;
      }
    }
  }
}
export function fft2(re, im, N) {
  for (let y = 0; y < N; y++) fft(re.subarray(y * N, (y + 1) * N), im.subarray(y * N, (y + 1) * N));
  const cr = new Float64Array(N), ci = new Float64Array(N);
  for (let x = 0; x < N; x++) {
    for (let y = 0; y < N; y++) { cr[y] = re[y * N + x]; ci[y] = im[y * N + x]; }
    fft(cr, ci);
    for (let y = 0; y < N; y++) { re[y * N + x] = cr[y]; im[y * N + x] = ci[y]; }
  }
}
// log-magnitude spectrum of an N x N crop (N a power of two), centred, windowed. Returns {L, disp}.
export function spectrumCrop(g, W, x0, y0, N) {
  const re = new Float64Array(N * N), im = new Float64Array(N * N);
  let mean = 0;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) mean += g[(y0 + y) * W + x0 + x];
  mean /= N * N;
  const win = new Float64Array(N); for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (N - 1));
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) re[y * N + x] = (g[(y0 + y) * W + x0 + x] - mean) * win[x] * win[y];
  fft2(re, im, N);
  const L = new Float32Array(N * N), h = N / 2;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) L[((y + h) % N) * N + ((x + h) % N)] = Math.log(Math.hypot(re[y * N + x], im[y * N + x]) + 1e-3);
  let m = 0; for (let i = 0; i < L.length; i++) m += L[i]; m /= L.length;
  let s2 = 0; for (let i = 0; i < L.length; i++) s2 += (L[i] - m) ** 2;
  const sd = Math.sqrt(s2 / L.length) || 1, disp = new Float32Array(N * N);
  for (let i = 0; i < L.length; i++) disp[i] = clamp((L[i] - (m - 1.5 * sd)) / (4.5 * sd), 0, 1);
  return { L, disp };
}
export function spectrum(g, W, H) {
  let N = 256; while (N > W || N > H) N >>= 1;
  if (N < 64) return null;
  const { L, disp } = spectrumCrop(g, W, (W - N) >> 1, (H - N) >> 1, N);
  const h = N / 2, R = h, sum = new Float64Array(R + 2), cnt = new Float64Array(R + 2);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const r = Math.round(Math.hypot(x - h, y - h)); if (r <= R) { sum[r] += L[y * N + x]; cnt[r]++; } }
  const spikes = [];
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const dx = x - h, dy = y - h, r = Math.hypot(dx, dy), rr = Math.round(r);
    if (rr > R || r < N * 0.1 || r > N * 0.47 || Math.abs(dx) <= 2 || Math.abs(dy) <= 2) continue;
    const res = L[y * N + x] - sum[rr] / cnt[rr];
    if (res > 2.6) spikes.push({ x, y, res });
  }
  spikes.sort((a, b) => b.res - a.res);
  return { N, disp, spikes, count: spikes.length };
}

// ---------------- grain ----------------
export function noiseStats(r, W, H, G = 8) {
  const cw = W / G, ch = H / G, P = Math.min(64, Math.floor(Math.min(cw, ch)));
  if (P < 8) return null;
  const cells = [];
  for (let gy = 0; gy < G; gy++) for (let gx = 0; gx < G; gx++) {
    const cx = Math.floor((gx + 0.5) * cw), cy = Math.floor((gy + 0.5) * ch), x0 = cx - (P >> 1), y0 = cy - (P >> 1);
    let s = 0, s2 = 0, n = 0;
    for (let y = y0 + 1; y < y0 + P - 1; y++) for (let x = x0 + 1; x < x0 + P - 1; x++) { const v = r[y * W + x]; s += v; s2 += v * v; n++; }
    const m = s / n; cells.push(Math.sqrt(Math.max(0, s2 / n - m * m)));
  }
  const sorted = cells.slice().sort((a, b) => a - b);
  return { G, P, cells, floor: sorted[Math.floor(sorted.length * 0.1)], median: sorted[sorted.length >> 1] };
}
export function cellCv(a, W, H, G = 8) {
  const cw = Math.floor(W / G), ch = Math.floor(H / G); if (!cw || !ch) return 0;
  const v = [];
  for (let gy = 0; gy < G; gy++) for (let gx = 0; gx < G; gx++) { let s = 0; for (let y = gy * ch; y < (gy + 1) * ch; y++) for (let x = gx * cw; x < (gx + 1) * cw; x++) s += a[y * W + x]; v.push(s / (cw * ch)); }
  const m = v.reduce((p, q) => p + q, 0) / v.length; if (!m) return 0;
  return Math.sqrt(v.reduce((p, q) => p + (q - m) ** 2, 0) / v.length) / m;
}
export function elaDiff(a, b, n) { // a, b: RGBA arrays of equal size
  const d = new Float32Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) d[i] = Math.max(Math.abs(a[j] - b[j]), Math.abs(a[j + 1] - b[j + 1]), Math.abs(a[j + 2] - b[j + 2]));
  return d;
}

// ---------------- colour maps (256-entry lookup tables, piecewise-linear) ----------------
function lut(stops) {
  const o = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255 * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(t)), f = t - k;
    for (let c = 0; c < 3; c++) o[i * 3 + c] = stops[k][c] * (1 - f) + stops[k + 1][c] * f;
  }
  return o;
}
export const LUTS = {
  viridis: lut([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]]),
  inferno: lut([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]]),
  jet: lut([[0, 0, 128], [0, 0, 255], [0, 255, 255], [255, 255, 0], [255, 0, 0], [128, 0, 0]]),
  bone: lut([[0, 0, 0], [84, 84, 116], [166, 198, 198], [255, 255, 255]]),
  gray: lut([[0, 0, 0], [255, 255, 255]]),
};
export function colorize(a01, name) {
  const T = LUTS[name], o = new Uint8ClampedArray(a01.length * 4);
  for (let i = 0, j = 0; i < a01.length; i++, j += 4) { const k = ((clamp(a01[i], 0, 1) * 255) | 0) * 3; o[j] = T[k]; o[j + 1] = T[k + 1]; o[j + 2] = T[k + 2]; o[j + 3] = 255; }
  return o;
}

// ---------------- provenance (file data) ----------------
const AISZ = new Set(['512x512', '768x768', '1024x1024', '1536x1536', '2048x2048', '1024x1536', '1536x1024', '1024x1792', '1792x1024', '832x1216', '1216x832', '896x1152', '1152x896', '1344x768', '768x1344', '1664x928', '928x1664']);
const GEN = [
  [/midjourney/i, 'Midjourney'], [/dall[\s\xb7.\-_]?e/i, 'DALL-E'], [/stable[\s_-]?diffusion|\bsdxl\b/i, 'Stable Diffusion'],
  [/adobe firefly|\bfirefly\b/i, 'Adobe Firefly'], [/\bimagen\b/i, 'Google Imagen'], [/gemini/i, 'Google Gemini'],
  [/black forest labs|\bflux\.?1/i, 'FLUX'], [/leonardo\.?ai/i, 'Leonardo'], [/comfyui/i, 'ComfyUI'], [/invokeai/i, 'InvokeAI'],
  [/ideogram/i, 'Ideogram'], [/openai|chatgpt/i, 'OpenAI'], [/\bsora\b/i, 'Sora'], [/runway(ml)?\b/i, 'Runway'],
  [/pika labs|pika\.art/i, 'Pika'], [/kling/i, 'Kling'], [/Steps: \d+, Sampler: /, 'Stable Diffusion (WebUI settings)'],
];
const SD_KEYS = new Set(['parameters', 'prompt', 'workflow', 'sd-metadata', 'Dream', 'invokeai_metadata']);
const EDITORS = /photoshop|lightroom|gimp|snapseed|canva|capture one|affinity/i;

function latin1(b) { let s = ''; const CH = 0x8000; for (let i = 0; i < b.length; i += CH) s += String.fromCharCode.apply(null, b.subarray(i, Math.min(b.length, i + CH))); return s; }
export function pickScanBytes(u8, head = 16 << 20, tail = 4 << 20) {
  if (u8.length <= head + tail) return u8;
  const o = new Uint8Array(head + tail); o.set(u8.subarray(0, head)); o.set(u8.subarray(u8.length - tail), head); return o;
}
export function parseExif(b) {
  if (!(b[0] === 0xFF && b[1] === 0xD8)) return null;
  let i = 2;
  while (i + 4 < b.length) {
    if (b[i] !== 0xFF) { i++; continue; }
    const m = b[i + 1];
    if (m === 0xDA || m === 0xD9) break;
    if (m === 0x01 || (m >= 0xD0 && m <= 0xD7) || m === 0xFF) { i += (m === 0xFF ? 1 : 2); continue; }
    const len = (b[i + 2] << 8) | b[i + 3];
    if (m === 0xE1 && b[i + 4] === 0x45 && b[i + 5] === 0x78 && b[i + 6] === 0x69 && b[i + 7] === 0x66) return readTiff(b, i + 10, Math.min(b.length, i + 2 + len));
    i += 2 + len;
  }
  return null;
}
function readTiff(b, base, end) {
  const le = b[base] === 0x49;
  const u16 = o => le ? (b[o] | (b[o + 1] << 8)) : ((b[o] << 8) | b[o + 1]);
  const u32 = o => le ? ((b[o] | (b[o + 1] << 8) | (b[o + 2] << 16) | (b[o + 3] << 24)) >>> 0) : (((b[o] << 24) | (b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3]) >>> 0);
  const sizes = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1 }, out = {};
  function ifd(off, depth) {
    let p = base + off; if (p + 2 > end || depth > 2) return;
    const n = u16(p); p += 2;
    for (let k = 0; k < n && p + 12 <= end; k++, p += 12) {
      const tag = u16(p), type = u16(p + 2), cnt = u32(p + 4), sz = (sizes[type] || 1) * cnt, vo = sz <= 4 ? p + 8 : base + u32(p + 8);
      if (vo + 1 > end) continue;
      let val;
      if (type === 2) { val = ''; for (let q = 0; q < cnt && vo + q < end; q++) { const c = b[vo + q]; if (!c) break; val += String.fromCharCode(c); } val = val.trim(); }
      else if (type === 3) val = u16(vo); else if (type === 4) val = u32(vo); else if (type === 5) val = u32(vo) / (u32(vo + 4) || 1); else continue;
      out[tag] = val;
      if (tag === 0x8769 && depth === 0) ifd(val, depth + 1);
    }
  }
  ifd(u32(base + 4), 0);
  return out;
}
export function scanFile(u8, kind) {
  const b = pickScanBytes(u8), s = latin1(b), sig = [], info = { hasCamera: false, c2pa: false };
  const hits = []; for (const [re, name] of GEN) if (re.test(s)) hits.push(name);
  const partial = /compositeWithTrainedAlgorithmicMedia|compositeSynthetic/.test(s);
  const full = /trainedAlgorithmicMedia|algorithmicMedia/.test(s.replace(/compositeWithTrainedAlgorithmicMedia/g, ''));
  info.c2pa = /c2pa/i.test(s) && /jum[bd]/i.test(s);
  const png = b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4E && b[3] === 0x47, jpeg = b[0] === 0xFF && b[1] === 0xD8;
  const pngKeys = [];
  if (png) {
    let p = 8;
    while (p + 12 <= b.length) {
      const len = ((b[p] << 24) | (b[p + 1] << 16) | (b[p + 2] << 8) | b[p + 3]) >>> 0, type = String.fromCharCode(b[p + 4], b[p + 5], b[p + 6], b[p + 7]);
      if (type === 'tEXt' || type === 'iTXt') { let q = p + 8, k = ''; while (q < p + 8 + len && b[q] !== 0 && k.length < 40) { k += String.fromCharCode(b[q]); q++; } pngKeys.push(k); }
      if (type === 'IEND') break; p += 12 + len;
    }
  }
  const sdKeys = pngKeys.filter(k => SD_KEYS.has(k));
  if (full) sig.push({ dir: 'ai', w: 4, strong: true, title: 'File declares it is AI-generated', text: 'The embedded metadata carries the standard "trained algorithmic media" label that AI tools add to media they create.' });
  if (partial) sig.push({ dir: 'ai', w: 3, strong: true, title: 'File says parts of it are AI-generated', text: 'The metadata marks this as a composite that includes AI-generated content (for example a generative-fill edit).' });
  if (hits.length) sig.push({ dir: 'ai', w: 4, strong: true, title: 'AI tool named in the file', text: 'The file data mentions: ' + hits.join(', ') + '.' });
  if (sdKeys.length) sig.push({ dir: 'ai', w: 4, strong: true, title: 'Image-generator settings saved inside', text: 'This PNG contains text chunks (' + sdKeys.join(', ') + ') that image generators write: prompts, seeds, samplers.' });
  if (info.c2pa) sig.push({ dir: 'info', w: 0, title: 'Content Credentials (C2PA) found', text: ((full || partial || hits.length) ? 'A signed provenance record is attached. See the AI evidence above. ' : 'A signed provenance record is attached; we found no AI label in it, but did not verify the signature. ') + 'To check the signature, upload the file at contentcredentials.org/verify.' });
  if (kind === 'image' && jpeg) {
    let ex = null; try { ex = parseExif(b); } catch (e) { ex = null; }
    if (ex) {
      const make = ex[0x010F], model = ex[0x0110], sw = ex[0x0131], shot = ex[0x829A] || ex[0x8827] || ex[0x829D];
      let bits = [make, model].filter(Boolean).join(' ');
      if (ex[0x829D]) bits += ' · f/' + (+ex[0x829D]).toFixed(1);
      if (ex[0x8827]) bits += ' · ISO ' + ex[0x8827];
      if (ex[0x9003]) bits += ' · ' + ex[0x9003];
      if ((make || model) && shot) { info.hasCamera = true; sig.push({ dir: 'real', w: -1, title: 'Camera shooting data present', text: bits + '. Real cameras write this; it can also be copied or faked, so it is a point for real, not proof.' }); }
      else if (make || model) { info.hasCamera = true; sig.push({ dir: 'real', w: -0.5, title: 'Camera make/model present', text: bits + '. Mild evidence (easy to fake).' }); }
      if (sw && !hits.length) sig.push({ dir: 'info', w: 0, title: 'Software tag: ' + sw, text: EDITORS.test(sw) ? 'The image went through an editing program. That does not mean AI by itself.' : 'Recorded by the device or app that saved the file.' });
    }
  }
  if (kind === 'video' && /com\.apple\.quicktime\.(make|model)/.test(s)) { info.hasCamera = true; sig.push({ dir: 'real', w: -0.5, title: 'Phone-camera tags in the video', text: 'Apple camera tags are present. Mild evidence (tags can be copied).' }); }
  if (!sig.length) sig.push({ dir: 'info', w: 0, title: 'No hidden data to read', text: 'No camera info, no AI tags, no Content Credentials. Social apps and screenshots strip this, and so do many AI workflows, so this is neutral.' });
  sig.forEach(x => x.stage = 'provenance');
  const strong = sig.some(x => x.strong);
  return { signals: sig, info, summary: strong ? 'The file itself names an AI tool or carries an AI label.' : info.c2pa ? 'Content Credentials present.' : info.hasCamera ? 'Camera data present.' : 'No provenance data found (neutral).' };
}

// ---------------- pixel signals + verdict ----------------
export function pixelSignals(o) {
  const s = [];
  if (o.noise) {
    const f = o.noise.floor;
    if (f < 0.5) s.push({ dir: 'ai', w: 0.6, title: 'Almost no grain', text: `The quietest patches have a noise level of ${f.toFixed(2)} (scale 0-255). Camera photos usually show some grain; AI images, strong denoising and screenshots can be this smooth. Weak hint.` });
    else if (f >= 1 && f <= 12) s.push({ dir: 'real', w: -0.4, title: 'Grain-like noise present', text: `Quiet patches still carry fine noise (level ${f.toFixed(2)}), the way sensors do. Some AI images add fake grain, so this is weak.` });
    else s.push({ dir: 'info', w: 0, title: 'Noise level', text: `Quietest patches measure ${f.toFixed(2)} on a 0-255 scale. Not distinctive either way.` });
  }
  const key = o.W0 + 'x' + o.H0, rev = o.H0 + 'x' + o.W0;
  if (!o.hasCamera && (AISZ.has(key) || AISZ.has(rev))) s.push({ dir: 'ai', w: 0.5, title: 'Typical AI output size', text: `At ${o.W0}x${o.H0} this matches sizes many image generators produce, and there is no camera data. Many ordinary images share these sizes, so it is very weak.` });
  if (o.spec && o.spec.count >= 10) s.push({ dir: 'info', w: 0, title: 'Regular dots in the frequency map', text: `The frequency panel shows ${o.spec.count} isolated bright points (circled in red). Repeating patterns come from resizing, JPEG compression and some generators. Shown for curiosity, not scored.` });
  if (o.elaCv != null && o.elaCv > 0.9) s.push({ dir: 'info', w: 0, title: 'Uneven re-save response', text: 'Some areas react to re-saving very differently from others. That can mean an edit or paste, but plain texture differences cause it too. Not scored, and not an AI test.' });
  s.forEach(x => x.stage = 'classic');
  return s;
}
export function callOf(p) { return p >= 0.6 ? 'ai' : p <= 0.4 ? 'real' : 'unsure'; }
export function combine(signals, votes, kind = 'image') {
  let score = signals.reduce((a, s) => a + (s.w || 0), 0);
  const strong = signals.some(s => s.strong), notes = [];
  const aiV = votes.filter(v => callOf(v.p_ai) === 'ai').length, realV = votes.filter(v => callOf(v.p_ai) === 'real').length, disagreement = aiV > 0 && realV > 0;
  if (votes.length) {
    const wsum = votes.reduce((a, v) => a + (v.weight || 1), 0) || 1, mean = votes.reduce((a, v) => a + v.p_ai * (v.weight || 1), 0) / wsum;
    score += (mean - 0.5) * (votes.length >= 2 ? 6 : 4);
    if (votes.length === 1) notes.push('Only one detector ran, so its vote counts for less.');
    if (disagreement) notes.push('Detectors disagree. Older or narrowly trained models are the usual reason; treat the result as a hunch.');
  } else notes.push("No trained detectors ran. Pixel hints alone can never say 'AI'.");
  if (kind === 'video') notes.push("Video compression erases grain and many image detectors weren't trained on video frames, so video results carry extra doubt.");
  let pos = clamp(0.5 + score / 6, 0.04, 0.96), call, level, label, sub;
  if (strong) { call = 'ai'; level = 'confirmed'; label = 'AI-made, and the file says so'; sub = 'Provenance data inside the file names an AI tool. That is the strongest kind of evidence this tool can get.'; pos = 0.97; }
  else if (score >= 1.5) { call = 'ai'; level = 'leans'; label = 'Leans AI'; sub = votes.length ? `${aiV} of ${votes.length} detectors flagged it, but nothing in the file proves it.` : 'Only weak hints. Treat it as a hunch.'; }
  else if (score <= -1.2) { call = 'real'; level = 'leans'; label = 'Leans real'; sub = 'Camera data and natural grain point to a real capture, but both can be faked.'; }
  else { call = 'unsure'; level = 'unsure'; label = "Can't tell"; sub = 'Nothing in the file or pixels settles it. A modern AI image and a real photo can look identical to these tests.'; }
  if (disagreement && level === 'leans') label += ' (contested)';
  return { call, level, label, sub, score: Math.round(score * 100) / 100, pos: Math.round(pos * 1000) / 1000, strong, ai_votes: aiV, real_votes: realV, total_votes: votes.length, disagreement, notes };
}
