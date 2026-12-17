"""Does the twin's EELS thickness (log-ratio t/lambda) respond to the instrument calibration factors?
Si (hesi), 40 nm, 200 kV, beta 20 mrad. Vary one profile field at a time (camLCal, magCal, dE, Cs, sourceSize,
convTEM) and the probe convergence alpha; compare the log-ratio t/lambda with the nominal case. Spectra at 1 pA,
0.001 s (no zero-loss saturation), averaged over 5 acquisitions after a reset."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); import temview_kit as tk
def log_ratio(E, y):
    i0 = np.argmax(y); j = i0 + np.argmin(y[i0:i0 + int(4 / (E[1] - E[0]))]); return float(np.log(y.sum() / y[:j].sum()))
tem = tk.connect(); base = tem.profile(); out = []
def measure(label, prof=None, **kw):
    tem.set_profile(dict(base, **(prof or {})))
    s = dict(mode='eels', specimen='hesi', kV=200, thickness_nm=40, eels_offset_eV=-10, eels_dispersion=0.05, eels_current_pA=1, eels_exposure_s=0.001, eels_beta_mrad=20, eels_detector='direct', convergence_mrad=22); s.update(kw)
    tem.set(**s); v = []
    for _ in range(5):
        a = tem.acquire(steps=2); c = a.meta['calibration']; y = np.asarray(a.arrays['spectrum'], float)
        E = c['energy_start_eV'] + c['energy_eV_per_channel'] * (np.arange(len(y)) + 0.5); v.append(log_ratio(E, y))
    r = dict(case=label, t_over_lambda=float(np.mean(v)), sd=float(np.std(v)), meta=c.get('t_over_lambda'), sat=c['saturated_channels'], beta=c['collection_semi_angle_mrad'], alpha=c['convergence_semi_angle_mrad'])
    out.append(r); print(f'{label:28s} t/lambda {r["t_over_lambda"]:.4f} (sd {r["sd"]:.4f}) meta {r["meta"]} | sat {r["sat"]} | beta reported {r["beta"]} alpha {r["alpha"]}', flush=True)
measure('nominal')
measure('camLCal 1.10', {'camLCal': 1.10}); measure('camLCal 0.90', {'camLCal': 0.90})
measure('magCal 0.95', {'magCal': 0.95}); measure('dE 1.2 eV', {'dE': 1.2}); measure('CsUnc 2.5', {'CsUnc': 2.5})
measure('sourceSize 1.5', {'sourceSize': 1.5}); measure('convTEM 0.5', {'convTEM': 0.5})
for al in (5, 10, 30, 40): measure(f'convergence {al} mrad', convergence_mrad=al)
for b in (10, 40): measure(f'beta {b} mrad', eels_beta_mrad=b)
tem.close(); json.dump(out, open('thickness_calib.json', 'w'), indent=1)
