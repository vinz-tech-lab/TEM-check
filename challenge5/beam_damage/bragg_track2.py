"""UiO-66 Bragg fading: track the reflections found in the pristine pattern (3x3 sum over a local annulus) through
the irradiation. Dose axis: the twin's own accumulation (radiolysis: dose x 0.5 per simulated second) and the
footprint's reported rate (dose per 1 s exposure)."""
import sys, json, numpy as np
from scipy import ndimage
from scipy.optimize import curve_fit
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk

def peaks(p, n=40, rmin=6):
    mx = ndimage.maximum_filter(p, 5) == p
    loc = (ndimage.uniform_filter(p, 7) * 49 - ndimage.uniform_filter(p, 3) * 9) / 40
    r = np.hypot(*(np.indices(p.shape) - (np.array(p.shape) / 2)[:, None, None]))
    v = np.where(mx & (r > rmin), p - loc, -np.inf); idx = np.argsort(v.ravel())[::-1][:n]
    return np.array(np.unravel_index(idx, p.shape)).T
def track(p, pk):
    s3 = ndimage.uniform_filter(p, 3) * 9; s7 = ndimage.uniform_filter(p, 7) * 49
    return float(sum(s3[y, x] - (s7[y, x] - s3[y, x]) * 9 / 40 for y, x in pk))

out = {}
f = lambda D, I0, dc, B: I0 * np.exp(-D / dc) + B
for kV in (300, 200, 80):
    tem = tk.connect(); tem.set(mode='diff', specimen='mof', kV=kV, dose=0.5, camera_length_mm=1000); tem.fresh_specimen()
    a = tem.acquire(steps=1); fp = a.meta['footprint']; Dc = fp['critical_dose_e_per_A2']; rate_fp = fp['dose_rate_e_per_A2_s']
    p0 = np.asarray(a.arrays['pattern'], float); pk = peaks(p0)
    ts = [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]; tnow = 0; I = []
    for tt in ts:
        if tt > tnow: tem.step(int(round((tt - tnow) / 0.05))); tnow = tt
        I.append(track(np.asarray(tem.acquire(steps=1).arrays['pattern'], float), pk))
    tem.close()
    t = np.array(ts); y = np.array(I) / I[0]; clk = t + 0.05 * (np.arange(len(t)) + 1); Dint = 0.5 * 0.5 * clk
    (I0, dcf, B), cov = curve_fit(f, Dint, y, p0=[1, Dc / 5, 0.1], maxfev=20000)
    k = np.argmax(y < np.exp(-1)); De = float(np.interp(np.exp(-1), [y[k], y[k - 1]], [Dint[k], Dint[k - 1]])) if k > 0 else float('nan')
    out[kV] = dict(Dc_twin=Dc, rate_footprint=rate_fp, rate_internal=0.5, t=ts, D_internal=Dint.tolist(), I_rel=y.tolist(), Dc_fit=float(dcf), Dc_fit_err=float(np.sqrt(cov[1, 1])), floor=float(B), D_1e=De)
    print(f'{kV} kV: twin Dc {Dc:.2f} e/A2 | footprint rate {rate_fp}/s vs internal 0.5/s | fit Dc(int) {dcf:.2f}+-{np.sqrt(cov[1,1]):.2f}, floor {B:.2f} | 1/e at D_int {De:.2f} = {De/Dc:.3f} Dc | I/I0 ' + ' '.join(f'{v:.2f}' for v in y), flush=True)
json.dump(out, open('bragg_track2.json', 'w'), indent=1)
