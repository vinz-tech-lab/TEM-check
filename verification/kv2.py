"""Second pass: repeats (3 noise seeds per point), projector calibration (camLCal, ellip, ellipAng) fitted on the
Au pattern at each kV with difffit, and lattice parameters measured after removing that ellipse from each pattern."""
import sys, json, numpy as np
from scipy import ndimage
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); sys.path.insert(0, '/home/claude/c3'); sys.path.insert(0, '/home/claude/work')
import temview_kit as tk, diffid as Df, difffit, ctffit
tem = tk.connect(); base = tem.profile()
prof = {'default': base, 'mysteryA': {**base, **json.load(open('/home/claude/final/challenge1/mystery-A.profile.json'))}}
def unellipse(p, cal):
    H, W = p.shape; cx, cy = cal['center']; th = np.radians(cal['ellipAng']); e = cal['ellip']
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); A = R @ np.diag([1 + e / 2, 1 - e / 2]) @ R.T
    y, x = np.mgrid[:H, :W].astype(float); v = np.stack([x - cx, y - cy]); s = np.tensordot(A, v, 1)
    return ndimage.map_coordinates(p, [s[1] + cy, s[0] + cx], order=1, mode='constant')
rows = []
for pname, pr in prof.items():
    tem.set_profile(pr); P = tem.profile(); tru = {k: P[k] for k in ('camLCal', 'ellip', 'ellipAng')}
    for kV in (80, 200, 300):
        lam = ctffit.wavelength_A(kV); kpx = 2 * 22 / (1000 * lam) / 256
        for seed in range(3):
            rng = np.random.default_rng(100 * kV + seed); r = dict(profile=pname, kV=kV, seed=seed)
            pats = {}
            for spec in ('au', 'si', 'sto'):
                tem.set(mode='diff', specimen=spec, kV=kV, camera_length_mm=1000, holder='room', tilt_x_deg=0, tilt_y_deg=0)
                p = np.asarray(tem.acquire().arrays['pattern'], float); pats[spec] = rng.poisson(p / p.mean() * 1000).astype(float)
            cal = difffit.fit_diffraction(pats['au'], kpx=kpx); r.update(camLCal=cal['camLCal'], ellip=cal['ellip'], ellipAng=cal['ellipAng'])
            for spec, p in pats.items():
                m0 = Df.measure(p, kpx / P['camLCal']); m1 = Df.measure(unellipse(p, cal), kpx / cal['camLCal'])
                r[f'{spec}_raw'] = m0['a_A']; r[f'{spec}_cor'] = m1['a_A']; r[f'{spec}_id'] = m1['specimen']
            rows.append(r)
        sel = [x for x in rows if x['profile'] == pname and x['kV'] == kV]
        f = lambda k: f"{np.mean([x[k] for x in sel]):.4f}±{np.std([x[k] for x in sel]):.4f}"
        print(f"{pname:9s} {kV:3d} kV | camLCal {f('camLCal')} (true {tru['camLCal']}) ellip {f('ellip')} (true {tru['ellip']}) ang {f('ellipAng')} (true {tru['ellipAng']})", flush=True)
        print(f"            Au raw {f('au_raw')} cor {f('au_cor')} | Si raw {f('si_raw')} cor {f('si_cor')} | STO raw {f('sto_raw')} cor {f('sto_cor')} | ids {set(x['au_id']+'/'+x['si_id']+'/'+x['sto_id'] for x in sel)}", flush=True)
json.dump(rows, open('kv2.json', 'w'), indent=1, default=float)
