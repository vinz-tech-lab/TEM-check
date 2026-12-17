import { join } from 'node:path'; import { pathToFileURL } from 'node:url';
const root = '/home/claude/repo/TEM-view'; const mod = (f) => import(pathToFileURL(join(root, 'js', f)).href);
const [{ Sim }, { defaultState }, ops, { ScriptCore }, { describe }] = await Promise.all([mod('sim.js'), mod('state.js'), mod('ops.js'), mod('scripting.js'), mod('voice.js')]);
const S = defaultState(); S.mode = 'tem'; S.spec = 'au'; const sim = new Sim(S); ops.specState(S, sim, 'au'); S.df = S.dfFam.tem;
const run = (op) => { ops.runOpState(S, sim, op); return describe(op); };
const core = new ScriptCore({ name: 'probe', S, sim, run, busy: () => null, scenarioApi: { S, sim, setSpec: (v) => ops.specState(S, sim, v), setMode: (m) => ops.modeState(S, sim, m) } });
core.call('set', { mode: 'diff', specimen: 'mof', kV: 200 }); sim.freshArea(); S.paused = true;
const bragg = (I, n) => { // sum of the 30 strongest local maxima outside the direct beam, over the diffuse level
  const pk = [];
  for (let y = 3; y < n - 3; y++) for (let x = 3; x < n - 3; x++) {
    if (Math.hypot(x - n / 2, y - n / 2) < 4) continue; const v = I[y * n + x]; let mx = true, s = 0;
    for (let dy = -2; dy <= 2 && mx; dy++) for (let dx = -2; dx <= 2; dx++) { const w = I[(y + dy) * n + x + dx]; if (w > v) { mx = false; break; } s += w; }
    if (mx) pk.push(v - (s - v) / 24);
  }
  pk.sort((a, b) => b - a); return pk.slice(0, 30).reduce((a, b) => a + b, 0);
};
for (const q of [0, 0.1, 0.25, 0.5, 1]) {
  sim.spec.dmg = q; sim.spec.damageVer++; sim.computeDiff();
  console.log(`dmg ${q}: jitter sd ${(7 * q).toFixed(2)} Å, strongest-30 Bragg excess ${bragg(sim.diff.I, sim.diff.n).toExponential(3)}, SA radius ${(S.sa*5).toFixed(0)} Å, poly=${!!sim.spec.poly}`);
}
