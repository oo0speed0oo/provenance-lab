// Run: node web-static/parity.test.mjs <dir with real.rgb, ai.rgb, expected.json>
import fs from 'node:fs';
import * as E from './engine.js';
const dir = process.argv[2]; const exp = JSON.parse(fs.readFileSync(dir + '/expected.json'));
let ok = true; const t = (n, c, extra = '') => { console.log((c ? 'PASS ' : 'FAIL ') + n + ' ' + extra); if (!c) ok = false; };
for (const k of ['real', 'ai']) {
  const { w, h } = exp[k], rgb = fs.readFileSync(`${dir}/${k}.rgb`), rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0, j = 0, p = 0; i < w * h; i++, j += 4, p += 3) { rgba[j] = rgb[p]; rgba[j + 1] = rgb[p + 1]; rgba[j + 2] = rgb[p + 2]; rgba[j + 3] = 255; }
  const g = E.toGray(rgba, w, h), ns = E.noiseStats(E.resid(g, w, h), w, h), sp = E.spectrum(g, w, h);
  t(`${k}: noise floor`, Math.abs(ns.floor - exp[k].floor) <= 0.08 * Math.max(1, exp[k].floor) + 0.05, `js=${ns.floor.toFixed(3)} py=${exp[k].floor.toFixed(3)}`);
  t(`${k}: spectral spikes`, Math.abs(sp.count - exp[k].spikes) <= 4, `js=${sp.count} py=${exp[k].spikes}`);
}
// provenance + verdict parity with the Python tests
const enc = s => new Uint8Array([...Buffer.from(s, 'latin1')]);
let r = E.scanFile(enc('\xFF\xD8xxx http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia yyy'), 'image');
t('AI label -> strong', r.signals.some(s => s.strong) && E.combine(r.signals, []).level === 'confirmed');
r = E.scanFile(enc('\xFF\xD8 Made with Midjourney v6'), 'image'); t('generator name', r.signals.some(s => s.strong && /Midjourney/.test(s.text)));
r = E.scanFile(enc('\xFF\xD8 plain'), 'image'); t('nothing -> unsure', E.combine(r.signals, []).call === 'unsure');
t('pixel hints alone never AI', E.combine(E.pixelSignals({ W0: 1024, H0: 1024, hasCamera: false, noise: { floor: .1 }, spec: { count: 50 }, elaCv: 2 }), []).call === 'unsure');
t('two strong detectors lean AI', E.combine([], [{ p_ai: .9 }, { p_ai: .9 }]).call === 'ai');
const c = E.combine([{ w: .6 }], [{ p_ai: .95 }, { p_ai: .9 }, { p_ai: .3 }]); t('contested label', /contested/.test(c.label) && c.disagreement);
console.log(ok ? 'ALL OK' : 'FAILURES'); process.exit(ok ? 0 : 1);
