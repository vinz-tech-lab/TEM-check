"""Drift in the twin: each holder is inserted (drift kick), then SrTiO3 [001] HAADF frames are taken at increasing
times. A frame records drift as a shear and an aspect change of the scan (rows are 2.4 s apart in time), exactly like a
scan-calibration error. Measured with the column-lattice fit; compared with the twin's drift law
v(t) = base + kick*exp(-t/tau) along the fixed direction 0.6 rad. Also: does the image move between frames?"""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); sys.path.insert(0, '/home/claude/work')
import temview_kit as tk, stemfit
H = {'room': (0.02, 0, 20), 'ln2': (0.05, 2.5, 30), 'lhe': (0.15, 4, 60), 'heat': (0.03, 0, 15)}
TIMES = [0, 10, 30, 60, 120, 300]
out = {}
for hold, (base, kick, tau) in H.items():
    tem = tk.connect(); rows = []; prev = None; tnow = 0
    tem.set(mode='stem', specimen='sto', kV=200, fov_nm=5, convergence_mrad=22, detector='haadf', corrector=True, holder=hold)
    for t in TIMES:
        if t > tnow: tem.step(int(round((t - tnow) / 0.05))); tnow = t
        im = np.asarray(tem.acquire().arrays['image'], float); f = stemfit.fit_stem(im)
        v = base + kick * np.exp(-t / tau); px = 50 / im.shape[0]; d = v * 2.4 / px  # px moved during one frame
        ux, uy = np.cos(0.6), np.sin(0.6)
        pred_shear = np.degrees(np.arctan(-ux * d / im.shape[0])); pred_asp = 1 / (1 + uy * d / im.shape[0])
        shift = None
        if prev is not None:
            F = np.fft.fft2(prev) * np.conj(np.fft.fft2(im)); c = np.abs(np.fft.ifft2(F / (np.abs(F) + 1e-9))); j = np.unravel_index(np.argmax(c), c.shape)
            shift = [((j[0] + im.shape[0] // 2) % im.shape[0]) - im.shape[0] // 2, ((j[1] + im.shape[1] // 2) % im.shape[1]) - im.shape[1] // 2]
        prev = im
        rows.append(dict(t=t, v_model=v, shear=f['scanShear'], aspect=f['scanAspect'], magCal=f['magCal'], pred_shear=pred_shear, pred_aspect=pred_asp, shift_px=shift))
        print(f'{hold:5s} t {t:4d}s  drift model {v:5.2f} A/s | measured shear {f["scanShear"]:+.3f} deg aspect {f["scanAspect"]:.4f} | predicted {pred_shear:+.3f} deg, {pred_asp:.4f} | frame shift {shift}', flush=True)
    out[hold] = rows; tem.close()
json.dump(out, open('drift_series.json', 'w'), indent=1, default=float)
