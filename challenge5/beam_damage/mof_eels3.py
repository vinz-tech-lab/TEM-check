"""UiO-66 critical dose from the C K carboxylate peak (288.5 eV), with the spectrum refreshed before every reading
(the twin does not recompute EELS on damage; a no-op exposure toggle forces it). Dose = twin's own accumulation,
0.5 x dose setting per simulated second, from the clock that step() returns. Fit h = a + (1-a) exp(-D/Dc)."""
import sys, json, numpy as np
from scipy.optimize import curve_fit
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
E = 270 + 0.05 * np.arange(2048)
def peak(y):
    return y[(E > 288.1) & (E < 288.9)].mean() - 0.5 * (y[(E > 286.6) & (E < 287.4)].mean() + y[(E > 290.0) & (E < 290.6)].mean())
f = lambda D, dc, a: a + (1 - a) * np.exp(-D / dc)
out = {}
for kV in (300, 200, 80):
    rate = 1.0; tem = tk.connect()
    tem.set(mode='eels', specimen='mof', kV=kV, dose=rate, eels_offset_eV=270, eels_dispersion=0.05, eels_current_pA=100, eels_exposure_s=1, eels_beta_mrad=20, eels_detector='direct')
    tem.fresh_specimen(); t0 = tem.step(1)['time_s'] - 0.05  # clock origin at the fresh area
    D, h, Dc = [], [], None; tog = 0
    for tt in (0, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80):
        now = tem.step(1)['time_s'] - t0
        if tt > now: now = tem.step(int(round((tt - now) / 0.05)))['time_s'] - t0
        tog ^= 1; tem.set(eels_exposure_s=1 + 0.001 * tog)  # force the spectrum to be recomputed for the present damage
        v = []
        for _ in range(4):
            a = tem.acquire(steps=1); Dc = Dc or a.meta['footprint'].get('critical_dose_e_per_A2'); v.append(peak(np.asarray(a.arrays['spectrum'], float)))
        tnow = tem.step(1)['time_s'] - t0 - 0.05
        D.append(0.5 * rate * 0.5 * (now + tnow)); h.append(np.mean(v))  # dose at the middle of the four readings
    tem.close()
    D = np.array(D); h = np.array(h) / h[0]
    (dc, a), cov = curve_fit(f, D, h, p0=[Dc, 0], maxfev=20000)
    q_grid = np.round((1 - np.exp(-D / Dc)) * 40) / 40  # the twin's quantized damage at those doses
    rms_model = float(np.sqrt(np.mean((h - (1 - q_grid)) ** 2)))
    out[kV] = dict(Dc_twin=Dc, Dc_fit=float(dc), Dc_err=float(np.sqrt(cov[0, 0])), residual=float(a), D=D.tolist(), h=h.tolist(), rms_vs_1_minus_q=rms_model)
    print(f'{kV} kV: twin Dc {Dc:.2f} | EELS fit Dc {dc:.2f}+-{np.sqrt(cov[0,0]):.2f} (ratio {dc/Dc:.3f}) residual {a:+.3f} | rms vs 1-q {rms_model:.3f} | D ' + ' '.join(f'{x:.1f}' for x in D) + ' | h ' + ' '.join(f'{x:.2f}' for x in h), flush=True)
json.dump(out, open('mof_eels3.json', 'w'), indent=1)
