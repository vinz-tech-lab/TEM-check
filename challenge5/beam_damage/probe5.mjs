import { join } from 'node:path'; import { pathToFileURL } from 'node:url';
const root = '/home/claude/repo/TEM-view'; const mod = (f) => import(pathToFileURL(join(root, 'js', f)).href);
const [{ Sim }, { defaultState }, ops, { ScriptCore }, { describe }] = await Promise.all([mod('sim.js'), mod('state.js'), mod('ops.js'), mod('scripting.js'), mod('voice.js')]);
const S = defaultState(); S.mode = 'tem'; S.spec = 'au'; const sim = new Sim(S); ops.specState(S, sim, 'au'); S.df = S.dfFam.tem;
const run = (op) => { ops.runOpState(S, sim, op); return describe(op); };
const core = new ScriptCore({ name: 'probe', S, sim, run, busy: () => null, scenarioApi: { S, sim, setSpec: (v) => ops.specState(S, sim, v), setMode: (m) => ops.modeState(S, sim, m) } });
for (const [kV, dose] of [[80, 2000], [200, 500], [200, 2500], [200, 6700], [300, 2500]]) {
  core.call('set', { mode: 'tem', specimen: 'gr', kV, dose }); sim.restoreSpecimen(); sim.freshArea();
  const row = [];
  for (let k = 0; k < 5; k++) { row.push(sim.spec.sputtered ?? 0); core.call('step', { n: 40 }); }
  console.log(`gr ${kV} kV dose ${S.dose}: fov ${sim.fovA().toFixed(0)} A, sputtered atoms at t=0,2,4,6,8 s: ${row.join(' ')} (paused ${S.paused}, speed ${S.speed}, twoD ${!!sim.spec.twoD})`);
}
