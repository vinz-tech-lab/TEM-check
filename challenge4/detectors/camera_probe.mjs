// TEM camera: fluorescent screen vs direct electron detector, with holder drift (realistic) after a stage kick.
import { join } from 'node:path'; import { pathToFileURL } from 'node:url';
const root = '/home/claude/repo/TEM-view'; const mod = (f) => import(pathToFileURL(join(root, 'js', f)).href);
const [{ Sim }, { defaultState }, ops, { ScriptCore }, { describe }] = await Promise.all([mod('sim.js'), mod('state.js'), mod('ops.js'), mod('scripting.js'), mod('voice.js')]);
const S = defaultState(); S.mode = 'tem'; S.spec = 'au'; const sim = new Sim(S); ops.specState(S, sim, 'au'); S.df = S.dfFam.tem;
const run = (op) => { ops.runOpState(S, sim, op); return describe(op); };
const core = new ScriptCore({ name: 'p', S, sim, run, busy: () => null, scenarioApi: { S, sim, setSpec: (v) => ops.specState(S, sim, v), setMode: (m) => ops.modeState(S, sim, m) } });
core.call('set', { mode: 'tem', specimen: 'au', kV: 200, realistic: true, fov_nm: 6 });
console.log('scripting default camera:', S.camera);
const contrast = (a) => { let m = 0, v = 0; for (const x of a) m += x; m /= a.length; for (const x of a) v += (x - m) ** 2; return Math.sqrt(v / a.length) / m; };
for (const kick of [0, 2, 8]) {
  const r = [];
  for (const cam of ['screen', 'ded']) {
    S.camera = cam; sim.kickDrift(kick, true); sim.invalidate('all'); sim.update(0); const img = Float32Array.from(sim.main.arr);
    r.push(`${cam}: contrast ${contrast(img).toFixed(4)} (drift ${sim.driftSpeed().toFixed(2)} A/s)`);
  }
  console.log(`kick ${kick} A/s -> ` + r.join(' | '));
}
