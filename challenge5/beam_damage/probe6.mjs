// Noise-free Bragg intensity of UiO-66 by resolution shell versus the damage variable q (twin's computeDiff).
import { join } from 'node:path'; import { pathToFileURL } from 'node:url'; import { writeFileSync } from 'node:fs';
const root = '/home/claude/repo/TEM-view'; const mod = (f) => import(pathToFileURL(join(root, 'js', f)).href);
const [{ Sim }, { defaultState }, ops, { ScriptCore }, { describe }] = await Promise.all([mod('sim.js'), mod('state.js'), mod('ops.js'), mod('scripting.js'), mod('voice.js')]);
const S = defaultState(); S.mode = 'tem'; S.spec = 'au'; const sim = new Sim(S); ops.specState(S, sim, 'au'); S.df = S.dfFam.tem;
const run = (op) => { ops.runOpState(S, sim, op); return describe(op); };
const core = new ScriptCore({ name: 'probe', S, sim, run, busy: () => null, scenarioApi: { S, sim, setSpec: (v) => ops.specState(S, sim, v), setMode: (m) => ops.modeState(S, sim, m) } });
const kV = +process.argv[2];
core.call('set', { mode: 'diff', specimen: 'mof', kV }); sim.freshArea(); S.paused = true;
const qs = [0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1]; const res = { kV, qs, I: [] };
let n, dk, pk;
for (const q of qs) {
  sim.spec.dmg = q; sim.spec.damageVer++; sim.computeDiff(); const I = sim.diff.I; n = sim.diff.n; dk = sim.diff.dk;
  if (!pk) { // reflections of the pristine pattern: local maxima well above the 7x7 surrounding
    pk = [];
    for (let y = 4; y < n - 4; y++) for (let x = 4; x < n - 4; x++) {
      const g = Math.hypot(x - n / 2, y - n / 2) * dk; if (g < 0.04 || g > 0.8) continue;
      const v = I[y * n + x]; let mx = true, s = 0, c = 0;
      for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) { const w = I[(y + dy) * n + x + dx]; if ((dy || dx) && w >= v) mx = false; if (Math.max(Math.abs(dx), Math.abs(dy)) === 3) { s += w; c++; } }
      if (mx && v > 20 * s / c) pk.push([x, y, g]);
    }
  }
  res.I.push(pk.map(([x, y]) => { let s = 0, c = 0; for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) if (Math.max(Math.abs(dx), Math.abs(dy)) === 3) { s += I[(y + dy) * n + x + dx]; c++; } return I[y * n + x] - s / c; }));
}
res.g = pk.map((p) => p[2]);
writeFileSync(`bragg_shell_${kV}.json`, JSON.stringify(res));
console.log(`${kV} kV: ${pk.length} reflections, g ${Math.min(...res.g).toFixed(3)}-${Math.max(...res.g).toFixed(3)} 1/A`);
