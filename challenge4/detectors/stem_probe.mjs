// STEM detector angles and camera-length calibration in the twin: dump the noise-free image for each setting.
import { join } from 'node:path'; import { pathToFileURL } from 'node:url'; import { writeFileSync } from 'node:fs';
const root = '/home/claude/repo/TEM-view'; const mod = (f) => import(pathToFileURL(join(root, 'js', f)).href);
const [{ Sim, stemDetType }, { defaultState }, ops, { ScriptCore }, { describe }] = await Promise.all([mod('sim.js'), mod('state.js'), mod('ops.js'), mod('scripting.js'), mod('voice.js')]);
const S = defaultState(); S.mode = 'tem'; S.spec = 'au'; const sim = new Sim(S); ops.specState(S, sim, 'au'); S.df = S.dfFam.tem;
const run = (op) => { ops.runOpState(S, sim, op); return describe(op); };
const core = new ScriptCore({ name: 'p', S, sim, run, busy: () => null, scenarioApi: { S, sim, setSpec: (v) => ops.specState(S, sim, v), setMode: (m) => ops.modeState(S, sim, m) } });
core.call('set', { mode: 'stem', specimen: 'sto', kV: 200, fov_nm: 3, convergence_mrad: 22, detector: 'haadf' });
const base = structuredClone(S.profile), log = [];
const shot = (tag, din, dout, cal = 1) => {
  S.detIn = din; S.detOut = dout; S.profile = { ...base, camLCal: cal }; sim.invalidate('all'); sim.computeSTEM();
  const a = Float32Array.from(sim.stemImg.img); writeFileSync(`arr/${tag}.f32`, Buffer.from(a.buffer));
  log.push({ tag, detIn: din, detOut: dout, camLCal: cal, type: stemDetType(din, dout, S.alpha), w: sim.stemImg.c });
};
for (const din of [25, 30, 40, 50, 60, 70, 90, 120, 160]) shot(`in${din}`, din, 200);
for (const dout of [100, 150, 250, 400]) shot(`out${dout}`, 70, dout);
for (const cal of [0.8, 0.9, 1.1, 1.25]) { shot(`adf30_cal${cal}`, 30, 200, cal); shot(`haadf70_cal${cal}`, 70, 200, cal); }
shot('adf30_cal1', 30, 200, 1);
for (const dout of [5, 10, 15, 22]) shot(`bf${dout}`, 0, dout);
for (const [i, o] of [[11, 22], [16, 24], [8, 24]]) shot(`abf${i}_${o}`, i, o);
writeFileSync('arr/log.json', JSON.stringify(log)); console.log(log.map((l) => `${l.tag}:${l.type}`).join(' '));
